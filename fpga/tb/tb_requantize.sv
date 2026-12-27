`timescale 1ns/1ps
// Self-checking testbench for rtl/requantize.sv against S1 hex vectors (from scripts/make_requant_vectors.py).
// Verifies valid/ready handshakes, backpressure stalls, synchronous reset flush, malformed files,
// and bit-exact double/single rounding across directed corners and random cases.
module tb_requantize;
  localparam int ACC_W = 32;
  localparam int DATA_W = 8;
  localparam int SHIFT_W = 32;
  localparam int DIRECTED_ROWS = 48; // 24 directed cases x 2 rounding modes

  logic                      clk = 1'b0;
  logic                      rst_n = 1'b0;
  logic                      in_valid = 1'b0;
  logic                      in_ready;
  logic signed [ACC_W-1:0]   acc = '0, mult = '0;
  logic signed [SHIFT_W-1:0] shift = '0;
  logic                      single_round = 1'b0;
  logic signed [DATA_W-1:0]  zp_out = '0, clamp_lo = -8'sd128, clamp_hi = 8'sd127;
  logic                      out_valid;
  logic                      out_ready = 1'b1;
  logic signed [DATA_W-1:0]  y;

  requantize #(
    .ACC_W(ACC_W),
    .DATA_W(DATA_W),
    .SHIFT_W(SHIFT_W)
  ) dut (
    .clk(clk),
    .rst_n(rst_n),
    .in_valid(in_valid),
    .in_ready(in_ready),
    .acc(acc),
    .mult(mult),
    .shift(shift),
    .single_round(single_round),
    .zp_out(zp_out),
    .clamp_lo(clamp_lo),
    .clamp_hi(clamp_hi),
    .out_valid(out_valid),
    .out_ready(out_ready),
    .y(y)
  );

  always #5 clk = ~clk;

  typedef struct {
    int                       idx;
    logic                     single;
    logic signed [DATA_W-1:0] exp_y;
  } exp_item_t;

  exp_item_t sb[$];

  function automatic string trim_line(input string s);
    int len;
    begin
      len = s.len();
      while (len > 0 && (s[len-1] == "\n" || s[len-1] == "\r" || s[len-1] == " " || s[len-1] == "\t"))
        len--;
      return s.substr(0, len - 1);
    end
  endfunction

  function automatic bit is_hex_str(input string s, input int exact_len);
    int i;
    byte c;
    begin
      if (s.len() != exact_len) return 1'b0;
      for (i = 0; i < exact_len; i++) begin
        c = s[i];
        if (!((c >= "0" && c <= "9") || (c >= "a" && c <= "f") || (c >= "A" && c <= "F")))
          return 1'b0;
      end
      return 1'b1;
    end
  endfunction

  task automatic fail_stop(input string msg);
    begin
      $display("tb_requantize FAIL: %s", msg);
      $fatal(1, "tb_requantize FAIL: %s", msg);
    end
  endtask

  task automatic reset_dut();
    begin
      rst_n = 1'b0;
      in_valid = 1'b0;
      out_ready = 1'b1;
      acc = '0;
      mult = '0;
      shift = '0;
      single_round = 1'b0;
      zp_out = '0;
      clamp_lo = -8'sd128;
      clamp_hi = 8'sd127;
      sb.delete();
      repeat (3) @(posedge clk);
      @(negedge clk);
      if (out_valid !== 1'b0 || y !== '0)
        fail_stop("reset did not clear out_valid and y");
      rst_n = 1'b1;
    end
  endtask

  task automatic test_reset_and_stall_flush();
    begin
      reset_dut();
      // Fill the pipeline while holding the receiver stalled.
      @(negedge clk);
      in_valid = 1'b1;
      acc = 32'sd45918;
      mult = 32'sd2047290786;
      shift = -32'sd9;
      single_round = 1'b0;
      zp_out = 8'sd0;
      clamp_lo = -8'sd128;
      clamp_hi = 8'sd127;
      out_ready = 1'b0;
      repeat (5) @(posedge clk);
      @(negedge clk);
      if (out_valid !== 1'b0) fail_stop("unexpected output before six enabled cycles");
      @(posedge clk);
      @(negedge clk);
      if (out_valid !== 1'b1 || in_ready !== 1'b0)
        fail_stop("backpressure did not assert out_valid and deassert in_ready");
      // Assert synchronous reset with every stage occupied.
      rst_n = 1'b0;
      in_valid = 1'b0;
      @(posedge clk);
      @(negedge clk);
      if (out_valid !== 1'b0 || y !== '0)
        fail_stop("synchronous reset did not flush stalled pipeline");
      out_ready = 1'b1;
      rst_n = 1'b1;
      repeat (6) begin
        @(posedge clk);
        if (out_valid !== 1'b0) fail_stop("spurious output after reset flush");
      end
      @(negedge clk);
      if (out_valid !== 1'b0)
        fail_stop("spurious out_valid observed after reset flush");
      rst_n = 1'b1;
    end
  endtask

  string vec_path = "out/s1/requant.mem";
  int fd;
  string raw_line, line;
  logic [31:0] header_n;
  logic [135:0] row_bits;
  int row_idx = 0;
  int double_cnt = 0;
  int single_cnt = 0;
  int mismatches = 0;
  int checked = 0;
  int stall_cycles = 0;
  int bubble_cycles = 0;
  int drain_cycles = 0;
  int cycle = 0;
  bit held_valid = 1'b0;
  logic signed [DATA_W-1:0] held_y = '0;

  task automatic check_output_beat();
    exp_item_t exp_item;
    begin
      if (held_valid && (out_valid !== 1'b1 || y !== held_y))
        fail_stop("output changed or dropped while stalled (out_valid && !out_ready)");
      if (out_valid && out_ready) begin
        if (sb.size() == 0)
          fail_stop("unexpected out_valid beat with empty scoreboard");
        exp_item = sb.pop_front();
        checked++;
        if (y !== exp_item.exp_y) begin
          mismatches++;
          if (mismatches <= 10)
            $display("MISMATCH row=%0d single=%0d rtl=%0d golden=%0d",
                     exp_item.idx, exp_item.single, $signed(y), $signed(exp_item.exp_y));
        end
        held_valid = 1'b0;
      end else if (out_valid && !out_ready) begin
        held_valid = 1'b1;
        held_y = y;
      end
    end
  endtask

  task automatic check_stall_in_ready();
    begin
      if (out_valid && !out_ready && in_ready !== 1'b0)
        fail_stop("in_ready asserted while out_valid && !out_ready");
    end
  endtask

  initial begin
    void'($value$plusargs("VEC=%s", vec_path));
    test_reset_and_stall_flush();
    reset_dut();

    fd = $fopen(vec_path, "r");
    if (fd == 0)
      fail_stop($sformatf("cannot open vector file '%s'", vec_path));

    if ($fgets(raw_line, fd) == 0)
      fail_stop($sformatf("empty vector file '%s'", vec_path));
    line = trim_line(raw_line);
    if (!is_hex_str(line, 8) || $sscanf(line, "%h", header_n) != 1 || header_n == 0)
      fail_stop($sformatf("invalid header '%s' in '%s'", line, vec_path));

    while (!$feof(fd)) begin
      if ($fgets(raw_line, fd) == 0) break;
      line = trim_line(raw_line);
      if (line.len() == 0)
        fail_stop($sformatf("unexpected blank line after row %0d in '%s'", row_idx, vec_path));
      if (!is_hex_str(line, 34) || $sscanf(line, "%h", row_bits) != 1)
        fail_stop($sformatf("malformed row %0d ('%s') in '%s'", row_idx, line, vec_path));

      row_idx++;
      // Drive handshake with deterministic upstream bubbles and downstream stalls.
      while (1) begin
        @(negedge clk);
        cycle++;
        out_ready = ((cycle % 17) != 0) && ((cycle % 17) != 1);
        if (!out_ready) stall_cycles++;

        if ((cycle % 13) == 0) begin
          in_valid = 1'b0;
          bubble_cycles++;
        end else begin
          in_valid     = 1'b1;
          single_round = row_bits[128];
          acc          = row_bits[127:96];
          mult         = row_bits[95:64];
          shift        = row_bits[63:32];
          zp_out       = row_bits[31:24];
          clamp_lo     = row_bits[23:16];
          clamp_hi     = row_bits[15:8];
        end

        @(posedge clk);
        check_output_beat();
        if (in_valid && in_ready) begin
          exp_item_t item;
          item.idx = row_idx - 1;
          item.single = single_round;
          item.exp_y = row_bits[7:0];
          sb.push_back(item);
          if (single_round) single_cnt++;
          else              double_cnt++;
          #1;
          check_stall_in_ready();
          break;
        end
        #1;
        check_stall_in_ready();
      end
    end
    $fclose(fd);

    // Drain remaining in-flight transactions with occasional backpressure.
    drain_cycles = 0;
    while (sb.size() > 0 || out_valid) begin
      drain_cycles++;
      if (drain_cycles > 64)
        fail_stop($sformatf("drain timeout: sb.size()=%0d out_valid=%0b", sb.size(), out_valid));
      @(negedge clk);
      in_valid = 1'b0;
      cycle++;
      out_ready = ((cycle % 7) != 0);
      if (!out_ready) stall_cycles++;
      @(posedge clk);
      check_output_beat();
      #1;
      check_stall_in_ready();
    end

    if (row_idx != DIRECTED_ROWS + 2 * int'(header_n))
      fail_stop($sformatf("row count %0d != expected %0d (header_n=%0d)",
                          row_idx, DIRECTED_ROWS + 2 * int'(header_n), header_n));
    if (checked != row_idx || double_cnt != (DIRECTED_ROWS / 2) + int'(header_n) ||
        single_cnt != (DIRECTED_ROWS / 2) + int'(header_n))
      fail_stop($sformatf("mode/checked count mismatch: checked=%0d double=%0d single=%0d",
                          checked, double_cnt, single_cnt));
    if (mismatches != 0)
      fail_stop($sformatf("%0d mismatches across %0d vectors", mismatches, checked));

    $display("tb_requantize: PASS (%0d vectors: %0d double, %0d single; stalls=%0d bubbles=%0d; 0 mismatches)",
             checked, double_cnt, single_cnt, stall_cycles, bubble_cycles);
    $finish;
  end
endmodule
