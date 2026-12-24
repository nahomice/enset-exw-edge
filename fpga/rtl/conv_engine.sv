// conv_engine.sv -- Shared P-lane MAC + single double-buffered requantize engine (S2 Option A).
//
// Function:
//   Executes CONV_2D (3x3 and 1x1), DEPTHWISE_CONV_2D (3x3), and FULLY_CONNECTED on one
//   shared array of P mac_unit lanes and one shared 3-stage requantize unit.
//   Parameter/weight/bias/mult/shift values are completely external (weight-agnostic).
//
// Parameters:
//   P       : output-channel parallelism (default 8; must satisfy dot_len >= P for full overlap)
//   DATA_W  : activation/weight/shift-compact signed width (default 8)
//   ACC_W   : accumulator/bias/multiplier signed width (default 32)
//   ADDR_W  : byte/word address width for activation SRAM (default 17, covers 73,728 B)
//   W_AW    : weight ROM per-lane address width (default 13, covers 6,020 B/lane @ P=8)
//   C_AW    : per-channel ROM address width (default 10, covers 744 padded channels @ P=8)
//   G_AW    : per-group bias ROM address width (default 7, covers 93 groups/lane @ P=8)
//
// Interface:
//   - Control: start (pulse in IDLE), busy, done (1-cycle pulse when final output accepted).
//   - Layer descriptor inputs (latched on start): mode (0=conv3x3, 1=conv1x1, 2=dw3x3, 3=fc),
//     in_h, in_w, out_h, out_w, in_ch, out_ch, stride, pad_top, pad_left, zp_in, zp_out,
//     clamp_lo, clamp_hi, w_base, g_base, ch_base.
//   - Activation read port (1-cycle synchronous SRAM read, canonical HWC byte-packed P-byte words):
//     in_rd_en, in_rd_word_addr, in_rd_word (P*DATA_W bits, lane 0 in LSB).
//     For mode 0/1/3, byte at in_rd_byte_lane is broadcast to all P lanes.
//     For mode 2 (depthwise, in_ch divisible by P), all P bytes go to lanes 0..P-1.
//   - Parameter ROM read ports (1-cycle synchronous read):
//     w_rd_addr -> w_rd_data[P], g_rd_addr -> bias_rd_data[P], ch_rd_addr -> mult_rd_data, shift_rd_data.
//   - Output stream (valid/ready): out_valid, out_ready, out_addr (linear HWC byte index), out_data.
//
// Latency (after start):
//   Per output pixel-group: max(dot_len + 1, P) cycles when un-stalled on out_ready,
//   plus 1-cycle RAM prefetch and 3-cycle requantize drain at layer end.
//
// Golden reference:
//   Matches exw.golden.GoldenModel._conv (modes 0/1/2, double rounding) and
//   exw.golden.GoldenModel.forward_int8 FC branch (mode 3, single rounding).
module conv_engine #(
  parameter int P      = 8,
  parameter int DATA_W = 8,
  parameter int ACC_W  = 32,
  parameter int ADDR_W = 17,
  parameter int W_AW   = 13,
  parameter int C_AW   = 10,
  parameter int G_AW   = 7
) (
  input  logic                          clk,
  input  logic                          rst_n,
  input  logic                          start,
  input  logic [1:0]                    mode,
  input  logic [8:0]                    in_h, in_w,
  input  logic [8:0]                    out_h, out_w,
  input  logic [8:0]                    in_ch, out_ch,
  input  logic [1:0]                    stride,
  input  logic [2:0]                    pad_top, pad_left,
  input  logic signed [DATA_W-1:0]      zp_in, zp_out,
  input  logic signed [DATA_W-1:0]      clamp_lo, clamp_hi,
  input  logic [W_AW-1:0]               w_base,
  input  logic [G_AW-1:0]               g_base,
  input  logic [C_AW-1:0]               ch_base,

  // Activation SRAM read port (1-cycle synchronous read, P bytes per word)
  output logic                          in_rd_en,
  output logic [ADDR_W-1:0]             in_rd_word_addr,
  input  logic [P*DATA_W-1:0]           in_rd_word,

  // Banked parameter ROM read ports (1-cycle synchronous read)
  output logic [W_AW-1:0]               w_rd_addr,
  input  logic signed [DATA_W-1:0]      w_rd_data [P],
  output logic [G_AW-1:0]               g_rd_addr,
  input  logic signed [ACC_W-1:0]       bias_rd_data [P],
  output logic                          ch_rd_en,
  output logic [C_AW-1:0]               ch_rd_addr,
  input  logic signed [ACC_W-1:0]       mult_rd_data,
  input  logic signed [DATA_W-1:0]      shift_rd_data,

  // Output stream (valid/ready, canonical HWC byte address)
  output logic                          out_valid,
  input  logic                          out_ready,
  output logic [ADDR_W-1:0]             out_addr,
  output logic signed [DATA_W-1:0]      out_data,

  output logic                          busy,
  output logic                          done
);
  localparam int LANE_W = (P > 1) ? $clog2(P) : 1;
  localparam int SHIFT_W = DATA_W;

  // Latched layer configuration
  logic [1:0]               l_mode;
  logic [8:0]               l_in_h, l_in_w, l_out_h, l_out_w, l_in_ch, l_out_ch;
  logic [1:0]               l_stride;
  logic [2:0]               l_pad_top, l_pad_left;
  logic signed [DATA_W-1:0] l_zp_in, l_zp_out, l_clamp_lo, l_clamp_hi;
  logic [W_AW-1:0]          l_w_base;
  logic [G_AW-1:0]          l_g_base;
  logic [C_AW-1:0]          l_ch_base;
  logic                     l_single_round;
  logic                     l_is_3x3;
  logic                     l_is_dw;
  logic [6:0]               l_groups;

  // FSM state
  typedef enum logic [2:0] {
    ST_IDLE,
    ST_BIAS,
    ST_MAC,
    ST_WAIT_BUF,
    ST_DRAIN
  } state_t;
  state_t state;

  // Spatial and channel loop counters (issue stage)
  logic [8:0] ho, wo, ic;
  logic [6:0] g;
  logic [1:0] kh, kw;
  logic [W_AW-1:0] w_off_group;
  logic [W_AW-1:0] tap_off;

  // 1-cycle RAM-aligned metadata driving mac_unit
  logic              m_valid, m_load_bias, m_last, m_pad;
  logic [LANE_W-1:0] m_byte_lane;
  logic [8:0]        m_ho, m_wo;
  logic [6:0]        m_g;
  logic [LANE_W:0]   m_active_lanes;
  logic [ADDR_W-1:0] m_out_pix_base;

  // MAC array signals (mac_out_ready stays 1; capture stalls issue in ST_WAIT_BUF)
  logic signed [DATA_W-1:0] mac_a [P];
  logic                     mac_in_ready [P];
  logic                     mac_out_valid [P];
  logic signed [ACC_W-1:0]  mac_acc [P];
  logic                     mac_last_d1;
  logic [8:0]               mac_ho_d1, mac_wo_d1;
  logic [6:0]               mac_g_d1;
  logic [LANE_W:0]          mac_active_d1;
  logic [ADDR_W-1:0]        mac_out_base_d1;

  genvar p;
  generate
    for (p = 0; p < P; p++) begin : gen_mac
      assign mac_a[p] = m_pad ? l_zp_in : (l_is_dw ? $signed(in_rd_word[p*DATA_W +: DATA_W])
                                                   : $signed(in_rd_word[m_byte_lane*DATA_W +: DATA_W]));
      mac_unit #(
        .DATA_W(DATA_W),
        .ACC_W(ACC_W)
      ) u_mac (
        .clk(clk),
        .rst_n(rst_n),
        .in_valid(m_valid),
        .in_ready(mac_in_ready[p]),
        .load_bias(m_load_bias),
        .bias(bias_rd_data[p]),
        .a(mac_a[p]),
        .w(w_rd_data[p]),
        .zp_in(l_zp_in),
        .out_valid(mac_out_valid[p]),
        .out_ready(1'b1),
        .acc(mac_acc[p])
      );
    end
  endgenerate

  // Double-buffered accumulator latch feeding 1 shared requantize unit
  logic                     drain_busy;
  logic signed [ACC_W-1:0]  acc_buf [P];
  logic [LANE_W:0]          drain_cnt, drain_idx;
  logic [C_AW-1:0]          drain_ch_base;
  logic [ADDR_W-1:0]        drain_out_base;
  logic                     drain_req_valid;
  logic [LANE_W:0]          drain_req_idx;
  logic [ADDR_W-1:0]        drain_req_addr;

  // Shared requantize signals (3 enabled cycles latency)
  logic                     rq_in_ready;
  logic                     rq_out_valid;
  logic signed [DATA_W-1:0] rq_y;
  logic [ADDR_W-1:0]        rq_addr_s1, rq_addr_s2, rq_addr_s3;
  logic                     rq_valid_s1, rq_valid_s2;

  assign ch_rd_en   = !(drain_req_valid && !rq_in_ready);
  assign ch_rd_addr = drain_ch_base + C_AW'(drain_idx);

  requantize #(
    .ACC_W(ACC_W),
    .DATA_W(DATA_W),
    .SHIFT_W(SHIFT_W)
  ) u_rq (
    .clk(clk),
    .rst_n(rst_n),
    .in_valid(drain_req_valid),
    .in_ready(rq_in_ready),
    .acc(acc_buf[drain_req_idx[LANE_W-1:0]]),
    .mult(mult_rd_data),
    .shift(shift_rd_data),
    .single_round(l_single_round),
    .zp_out(l_zp_out),
    .clamp_lo(l_clamp_lo),
    .clamp_hi(l_clamp_hi),
    .out_valid(rq_out_valid),
    .out_ready(out_ready),
    .y(rq_y)
  );

  // Align output byte address with requantize's 3-stage pipeline (advances iff rq_in_ready)
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      rq_valid_s1 <= 1'b0;
      rq_valid_s2 <= 1'b0;
      rq_addr_s1  <= '0;
      rq_addr_s2  <= '0;
      rq_addr_s3  <= '0;
    end else if (rq_in_ready) begin
      rq_valid_s1 <= drain_req_valid;
      rq_addr_s1  <= drain_req_addr;
      rq_valid_s2 <= rq_valid_s1;
      rq_addr_s2  <= rq_addr_s1;
      rq_addr_s3  <= rq_addr_s2;
    end
  end

  assign out_valid = rq_out_valid;
  assign out_data  = rq_y;
  assign out_addr  = rq_addr_s3;

  // Combinational address calculation for the current issue tap
  logic signed [10:0] iy_s, ix_s;
  logic               cur_pad;
  logic [ADDR_W-1:0]  cur_byte_addr;
  logic [ADDR_W-1:0]  cur_word_addr;
  logic [LANE_W-1:0]  cur_byte_lane;
  logic [ADDR_W-1:0]  cur_out_pix_base;
  logic [LANE_W:0]    cur_active_lanes;
  logic               cur_last_tap;
  logic [8:0]         cur_in_groups;
  logic               cur_last_pixel_group;

  always_comb begin
    iy_s = $signed({2'b00, ho}) * $signed({9'b0, l_stride})
         + $signed({9'b0, kh}) - $signed({8'b0, l_pad_top});
    ix_s = $signed({2'b00, wo}) * $signed({9'b0, l_stride})
         + $signed({9'b0, kw}) - $signed({8'b0, l_pad_left});

    if (l_is_3x3)
      cur_pad = (iy_s < 0) || (iy_s >= $signed({2'b00, l_in_h}))
             || (ix_s < 0) || (ix_s >= $signed({2'b00, l_in_w}));
    else
      cur_pad = 1'b0;

    cur_in_groups = l_in_ch >> LANE_W;
    if (l_is_dw) begin
      cur_byte_addr = '0;
      cur_byte_lane = '0;
      cur_word_addr = cur_pad ? '0
                    : (ADDR_W'(iy_s[8:0]) * ADDR_W'(l_in_w) + ADDR_W'(ix_s[8:0])) * ADDR_W'(cur_in_groups) + ADDR_W'(g);
    end else if (l_is_3x3) begin
      cur_byte_addr = cur_pad ? '0
                    : (ADDR_W'(iy_s[8:0]) * ADDR_W'(l_in_w) + ADDR_W'(ix_s[8:0])) * ADDR_W'(l_in_ch) + ADDR_W'(ic);
      cur_word_addr = cur_byte_addr >> LANE_W;
      cur_byte_lane = cur_byte_addr[LANE_W-1:0];
    end else begin
      cur_byte_addr = (ADDR_W'(ho) * ADDR_W'(l_in_w) + ADDR_W'(wo)) * ADDR_W'(l_in_ch) + ADDR_W'(ic);
      cur_word_addr = cur_byte_addr >> LANE_W;
      cur_byte_lane = cur_byte_addr[LANE_W-1:0];
    end

    cur_out_pix_base = (ADDR_W'(ho) * ADDR_W'(l_out_w) + ADDR_W'(wo)) * ADDR_W'(l_out_ch) + (ADDR_W'(g) << LANE_W);
    if ((l_out_ch - (9'(g) << LANE_W)) < 9'(P))
      cur_active_lanes = l_out_ch[LANE_W:0] - (g[LANE_W:0] << LANE_W);
    else
      cur_active_lanes = P[LANE_W:0];

    if (l_is_dw)
      cur_last_tap = (kh == 2'd2) && (kw == 2'd2);
    else if (l_is_3x3)
      cur_last_tap = (kh == 2'd2) && (kw == 2'd2) && (ic == (l_in_ch - 9'd1));
    else
      cur_last_tap = (ic == (l_in_ch - 9'd1));

    cur_last_pixel_group = (ho == (l_out_h - 9'd1)) && (wo == (l_out_w - 9'd1)) && (g == (l_groups - 7'd1));
  end

  assign in_rd_en        = (state == ST_MAC) && !cur_pad;
  assign in_rd_word_addr = cur_word_addr;
  assign w_rd_addr       = l_w_base + w_off_group + tap_off;
  assign g_rd_addr       = l_g_base + G_AW'(g);
  assign busy            = (state != ST_IDLE);

  // Main sequencer, MAC capture, and requantizer drain control
  logic pending_capture;
  integer i;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state           <= ST_IDLE;
      done            <= 1'b0;
      m_valid         <= 1'b0;
      m_load_bias     <= 1'b0;
      m_last          <= 1'b0;
      m_pad           <= 1'b0;
      m_byte_lane     <= '0;
      m_ho            <= '0;
      m_wo            <= '0;
      m_g             <= '0;
      m_active_lanes  <= '0;
      m_out_pix_base  <= '0;
      mac_last_d1     <= 1'b0;
      mac_ho_d1       <= '0;
      mac_wo_d1       <= '0;
      mac_g_d1        <= '0;
      mac_active_d1   <= '0;
      mac_out_base_d1 <= '0;
      pending_capture <= 1'b0;
      drain_busy      <= 1'b0;
      drain_cnt       <= '0;
      drain_idx       <= '0;
      drain_ch_base   <= '0;
      drain_out_base  <= '0;
      drain_req_valid <= 1'b0;
      drain_req_idx   <= '0;
      drain_req_addr  <= '0;
      ho              <= '0;
      wo              <= '0;
      g               <= '0;
      kh              <= '0;
      kw              <= '0;
      ic              <= '0;
      w_off_group     <= '0;
      tap_off         <= '0;
      l_mode          <= '0;
      l_in_h          <= '0;
      l_in_w          <= '0;
      l_out_h         <= '0;
      l_out_w         <= '0;
      l_in_ch         <= '0;
      l_out_ch        <= '0;
      l_stride        <= '0;
      l_pad_top       <= '0;
      l_pad_left      <= '0;
      l_zp_in         <= '0;
      l_zp_out        <= '0;
      l_clamp_lo      <= '0;
      l_clamp_hi      <= '0;
      l_w_base        <= '0;
      l_g_base        <= '0;
      l_ch_base       <= '0;
      l_single_round  <= 1'b0;
      l_is_3x3        <= 1'b0;
      l_is_dw         <= 1'b0;
      l_groups        <= '0;
    end else begin
      done <= 1'b0;

      // Default pipeline advance for RAM-aligned MAC metadata
      m_valid     <= 1'b0;
      m_load_bias <= 1'b0;
      m_last      <= 1'b0;

      // Track final MAC sum arriving 1 cycle after m_last
      mac_last_d1     <= m_valid && m_last;
      mac_ho_d1       <= m_ho;
      mac_wo_d1       <= m_wo;
      mac_g_d1        <= m_g;
      mac_active_d1   <= m_active_lanes;
      mac_out_base_d1 <= m_out_pix_base;

      // Handle double-buffered drain into requantize (1-cycle ROM read prefetch)
      if (drain_req_valid && !rq_in_ready) begin
        // Hold drain_req_* stable while requantize is backpressured
      end else begin
        drain_req_valid <= 1'b0;
        if (drain_busy) begin
          if (drain_idx < drain_cnt) begin
            drain_req_valid <= 1'b1;
            drain_req_idx   <= drain_idx;
            drain_req_addr  <= drain_out_base + ADDR_W'(drain_idx);
            drain_idx       <= drain_idx + 1'b1;
          end else begin
            drain_busy <= 1'b0;
          end
        end
      end

      // Capture finished MAC accumulators into acc_buf when drain is idle
      if (mac_last_d1 || pending_capture) begin
        if (!drain_busy) begin
          for (i = 0; i < P; i++)
            acc_buf[i] <= mac_acc[i];
          drain_busy      <= 1'b1;
          drain_cnt       <= mac_active_d1;
          drain_idx       <= '0;
          drain_ch_base   <= l_ch_base + (C_AW'(mac_g_d1) << LANE_W);
          drain_out_base  <= mac_out_base_d1;
          pending_capture <= 1'b0;
        end else begin
          pending_capture <= 1'b1;
        end
      end

      // Main layer issue FSM
      case (state)
        ST_IDLE: begin
          if (start) begin
            l_mode         <= mode;
            l_in_h         <= in_h;
            l_in_w         <= in_w;
            l_out_h        <= out_h;
            l_out_w        <= out_w;
            l_in_ch        <= in_ch;
            l_out_ch       <= out_ch;
            l_stride       <= stride;
            l_pad_top      <= pad_top;
            l_pad_left     <= pad_left;
            l_zp_in        <= zp_in;
            l_zp_out       <= zp_out;
            l_clamp_lo     <= clamp_lo;
            l_clamp_hi     <= clamp_hi;
            l_w_base       <= w_base;
            l_g_base       <= g_base;
            l_ch_base      <= ch_base;
            l_single_round <= (mode == 2'd3);
            l_is_3x3       <= (mode == 2'd0) || (mode == 2'd2);
            l_is_dw        <= (mode == 2'd2);
            l_groups       <= (out_ch + P - 1) >> LANE_W;
            ho             <= '0;
            wo             <= '0;
            g              <= '0;
            kh             <= '0;
            kw             <= '0;
            ic             <= '0;
            w_off_group    <= '0;
            tap_off        <= '0;
            state          <= ST_BIAS;
          end
        end

        ST_BIAS: begin
          // Wait before overwriting mac_acc if the previous group's capture is still pending.
          if (pending_capture || (mac_last_d1 && drain_busy)) begin
            state <= ST_BIAS;
          end else begin
            m_valid     <= 1'b1;
            m_load_bias <= 1'b1;
            m_last      <= 1'b0;
            m_pad       <= 1'b0;
            kh          <= '0;
            kw          <= '0;
            ic          <= '0;
            tap_off     <= '0;
            state       <= ST_MAC;
          end
        end

        ST_MAC: begin
          m_valid        <= 1'b1;
          m_load_bias    <= 1'b0;
          m_pad          <= cur_pad;
          m_byte_lane    <= cur_byte_lane;
          m_ho           <= ho;
          m_wo           <= wo;
          m_g            <= g;
          m_active_lanes <= cur_active_lanes;
          m_out_pix_base <= cur_out_pix_base;
          m_last         <= cur_last_tap;

          if (cur_last_tap) begin
            if (cur_last_pixel_group) begin
              state <= ST_DRAIN;
            end else begin
              // Advance (g, wo, ho); keep weight group offset matching g
              if (g == (l_groups - 7'd1)) begin
                g           <= '0;
                w_off_group <= '0;
                if (wo == (l_out_w - 9'd1)) begin
                  wo <= '0;
                  ho <= ho + 9'd1;
                end else begin
                  wo <= wo + 9'd1;
                end
              end else begin
                g           <= g + 7'd1;
                w_off_group <= w_off_group + tap_off + 1'b1;
              end
              // Avoid overwriting mac_acc if the previous capture hasn't landed in acc_buf yet.
              state <= (pending_capture || mac_last_d1 || drain_busy) ? ST_WAIT_BUF : ST_BIAS;
            end
          end else begin
            tap_off <= tap_off + 1'b1;
            if (l_is_dw) begin
              if (kw == 2'd2) begin
                kw <= '0;
                kh <= kh + 2'd1;
              end else begin
                kw <= kw + 2'd1;
              end
            end else if (l_is_3x3) begin
              if (ic == (l_in_ch - 9'd1)) begin
                ic <= '0;
                if (kw == 2'd2) begin
                  kw <= '0;
                  kh <= kh + 2'd1;
                end else begin
                  kw <= kw + 2'd1;
                end
              end else begin
                ic <= ic + 9'd1;
              end
            end else begin
              ic <= ic + 9'd1;
            end
          end
        end

        ST_WAIT_BUF: begin
          // Only issue next bias once acc_buf is safe to overwrite (previous sum captured).
          if (!m_valid && !mac_last_d1 && !pending_capture)
            state <= ST_BIAS;
        end

        ST_DRAIN: begin
          if (!m_valid && !mac_last_d1 && !pending_capture && !drain_busy
              && !drain_req_valid && !rq_valid_s1 && !rq_valid_s2 && !rq_out_valid) begin
            done  <= 1'b1;
            state <= ST_IDLE;
          end
        end

        default: state <= ST_IDLE;
      endcase
    end
  end
endmodule
