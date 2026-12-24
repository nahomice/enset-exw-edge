// avgpool_fc.sv -- Global AVERAGE_POOL_2D (KxK -> 1x1) unit (S2 Option A).
//
// Function:
//   Computes global average pooling over (in_h x in_w) per channel using signed INT32
//   accumulation and exact round-half-away-from-zero division:
//     avg = (acc > 0) ? (acc + (N/2)) / N : -((-acc + (N/2)) / N)   where N = in_h * in_w.
//   Clamped to signed DATA_W range.
//   Note: Per approved S2 Option A (fpga/docs/microarchitecture.md), L11 FULLY_CONNECTED
//   (256->3, single rounding) executes on the shared P=8 conv_engine array (mode=2'd3)
//   to avoid duplicating MAC and requantize hardware.
//
// Parameters:
//   DATA_W : signed activation width (default 8)
//   ACC_W  : accumulator width (default 32)
//   ADDR_W : byte address width for activation SRAM (default 17)
//
// Interface:
//   - Control: start (1-cycle pulse in IDLE), in_h, in_w, ch, busy, done (1-cycle pulse).
//   - Input read port (1-cycle synchronous byte read): in_rd_en, in_rd_addr, in_rd_data.
//   - Output stream (valid/ready): out_valid, out_ready, out_addr (channel index), out_data.
//
// Latency:
//   Per channel: (in_h * in_w) + 3 cycles (un-stalled on out_ready); exact divider uses
//   iterative shift/subtract on |acc| + (N/2) only when N != 36, or exact constant
//   division by 36 (default fast path for 6x6 pooling: 1 cycle).
//   Total for L09 (6x6x256): ~256 * 39 = 9,984 cycles.
//
// Golden reference:
//   Matches exw.golden.GoldenModel.forward_int8 AVERAGE_POOL_2D branch bit-for-bit.
module avgpool_fc #(
  parameter int DATA_W = 8,
  parameter int ACC_W  = 32,
  parameter int ADDR_W = 17
) (
  input  logic                     clk,
  input  logic                     rst_n,
  input  logic                     start,
  input  logic [8:0]               in_h, in_w,
  input  logic [8:0]               ch,

  // Input activation byte read port (1-cycle synchronous read, HWC row-major)
  output logic                     in_rd_en,
  output logic [ADDR_W-1:0]        in_rd_addr,
  input  logic signed [DATA_W-1:0] in_rd_data,

  // Output stream (valid/ready)
  output logic                     out_valid,
  input  logic                     out_ready,
  output logic [ADDR_W-1:0]        out_addr,
  output logic signed [DATA_W-1:0] out_data,

  output logic                     busy,
  output logic                     done
);
  typedef enum logic [2:0] {
    ST_IDLE,
    ST_ACC,
    ST_WAIT_LAST,
    ST_DIV,
    ST_OUT
  } state_t;
  state_t state;

  logic [8:0]              l_h, l_w, l_ch;
  logic [17:0]             l_n;
  logic [8:0]              c;
  logic [17:0]             idx_pix;
  logic                    rd_valid_d1;
  logic signed [ACC_W-1:0] acc;

  // Iterative restoring divider for general N (also exact for N=36)
  logic                    div_neg;
  logic [ACC_W-1:0]        div_rem, div_quot;
  logic [5:0]              div_bit;
  localparam signed [ACC_W-1:0] DATA_MIN = -(1 <<< (DATA_W - 1));
  localparam signed [ACC_W-1:0] DATA_MAX =  (1 <<< (DATA_W - 1)) - 1;

  assign in_rd_en   = (state == ST_ACC);
  assign in_rd_addr = ADDR_W'(idx_pix) * ADDR_W'(l_ch) + ADDR_W'(c);
  assign busy       = (state != ST_IDLE);

  logic [ACC_W-1:0]        div36_fast;
  logic [ACC_W-1:0]        shifted_d, q_final;
  logic signed [ACC_W-1:0] signed_q36, signed_qgen;

  // Exact constant reciprocal for 6x6 pooling: floor(mag / 36) = (mag * 3641) >> 17
  // Verified across all mag in [0, 16383] (max 6x6 |acc|+18 is 4626).
  assign div36_fast  = (div_rem * 32'd3641) >> 17;
  assign signed_q36  = div_neg ? -$signed(div36_fast) : $signed(div36_fast);
  assign shifted_d   = ACC_W'(l_n) << div_bit;
  assign q_final     = (div_rem >= ACC_W'(l_n)) ? (div_quot | 32'd1) : div_quot;
  assign signed_qgen = div_neg ? -$signed(q_final) : $signed(q_final);

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state       <= ST_IDLE;
      done        <= 1'b0;
      out_valid   <= 1'b0;
      out_addr    <= '0;
      out_data    <= '0;
      l_h         <= '0;
      l_w         <= '0;
      l_ch        <= '0;
      l_n         <= '0;
      c           <= '0;
      idx_pix     <= '0;
      rd_valid_d1 <= 1'b0;
      acc         <= '0;
      div_neg     <= 1'b0;
      div_rem     <= '0;
      div_quot    <= '0;
      div_bit     <= '0;
    end else begin
      done        <= 1'b0;
      rd_valid_d1 <= in_rd_en;

      if (rd_valid_d1)
        acc <= acc + ACC_W'(in_rd_data);

      case (state)
        ST_IDLE: begin
          out_valid <= 1'b0;
          if (start) begin
            l_h     <= in_h;
            l_w     <= in_w;
            l_ch    <= ch;
            l_n     <= in_h * in_w;
            c       <= '0;
            idx_pix <= '0;
            acc     <= '0;
            state   <= ST_ACC;
          end
        end

        ST_ACC: begin
          if (idx_pix == (l_n - 18'd1)) begin
            state <= ST_WAIT_LAST;
          end else begin
            idx_pix <= idx_pix + 18'd1;
          end
        end

        ST_WAIT_LAST: begin
          // Wait 1 cycle so rd_valid_d1 accumulates the final sample into acc.
          if (!rd_valid_d1) begin
            if (acc > 0) begin
              div_neg <= 1'b0;
              div_rem <= acc + (l_n >> 1);
            end else begin
              div_neg <= 1'b1;
              div_rem <= (-acc) + (l_n >> 1);
            end
            div_quot <= '0;
            div_bit  <= 6'd15;
            state    <= ST_DIV;
          end
        end

        ST_DIV: begin
          if (l_n == 18'd36 && div_rem <= 32'd16383) begin
            if (signed_q36 < DATA_MIN)      out_data <= DATA_MIN[DATA_W-1:0];
            else if (signed_q36 > DATA_MAX) out_data <= DATA_MAX[DATA_W-1:0];
            else                            out_data <= signed_q36[DATA_W-1:0];
            out_addr  <= ADDR_W'(c);
            out_valid <= 1'b1;
            state     <= ST_OUT;
          end else begin
            if (div_rem >= shifted_d) begin
              div_rem  <= div_rem - shifted_d;
              div_quot <= div_quot | (32'd1 << div_bit);
            end
            if (div_bit == 6'd0) begin
              if (signed_qgen < DATA_MIN)      out_data <= DATA_MIN[DATA_W-1:0];
              else if (signed_qgen > DATA_MAX) out_data <= DATA_MAX[DATA_W-1:0];
              else                             out_data <= signed_qgen[DATA_W-1:0];
              out_addr  <= ADDR_W'(c);
              out_valid <= 1'b1;
              state     <= ST_OUT;
            end else begin
              div_bit <= div_bit - 6'd1;
            end
          end
        end

        ST_OUT: begin
          if (out_valid && out_ready) begin
            out_valid <= 1'b0;
            acc       <= '0;
            idx_pix   <= '0;
            if (c == (l_ch - 9'd1)) begin
              done  <= 1'b1;
              state <= ST_IDLE;
            end else begin
              c     <= c + 9'd1;
              state <= ST_ACC;
            end
          end
        end

        default: state <= ST_IDLE;
      endcase
    end
  end
endmodule
