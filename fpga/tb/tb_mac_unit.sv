`timescale 1ns/1ps
// Self-checking testbench for rtl/mac_unit.sv against S1 hex vectors (from scripts/make_requant_vectors.py).
// Verifies valid/ready handshakes, backpressure stalls, synchronous reset flush, malformed files,
// and bit-exact INT32 bias-load and MAC accumulation across directed corners and random dot products.
module tb_mac_unit;
  localparam int DATA_W = 8;
  localparam int ACC_W = 32;
  localparam int DIRECTED_ROWS = 16;
  localparam int DOT_LEN = 250;

  logic                    clk = 1'b0;
  logic                    rst_n = 1'b0;
  logic                    in_valid = 1'b0;
  logic                    in_ready;
  logic                    load_bias = 1'b0;
  logic signed [ACC_W-1:0] bias = '0;
  logic signed [DATA_W-1:0] a = '0, w = '0, zp_in = '0;
  logic                    out_valid;
  logic                    out_ready = 1'b1;
  logic signed [ACC_W-1:0] acc;

  mac_unit #(
    .DATA_W(DATA_W),
    .ACC_W(ACC_W)
  ) dut (
    .clk(clk),
    .rst_n(rst_n),
    .in_valid(in_valid),
    .in_ready(in_ready),
    .load_bias(load_bias),
    .bias(bias),
    .a(a),
    .w(w),
    .zp_in(zp_in),
    .out_valid(out_valid),
    .out_ready(out_ready),
    .acc(acc)
  );

  always #5 clk = ~clk;

  typedef struct {
    int                      idx;
    logic                    load;
    logic signed [ACC_W-1:0] exp_acc;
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
      $display("tb_mac_unit FAIL: %s", msg);
      $fatal(1, "tb_mac_unit FAIL: %s", msg);
    end
  endtask

  task automatic reset_dut();
    begin
      rst_n = 1'b0;
      in_valid = 1'b0;
      out_ready = 1'b1;
      load_bias = 1'b0;
      bias = '0;
      a = '0;
      w = '0;
      zp_in = '0;
      sb.delete();
      repeat (3) @(posedge clk);
      @(negedge clk);
      if (out_valid !== 1'b0 || acc !== '0)
        fail_stop("reset did not clear out_valid and acc");
      rst_n = 1'b1;
    end
  endtask

  task automatic test_reset_and_stall_flush();
    begin
      reset_dut();
      @(negedge clk);
      in_valid = 1'b1;
      load_bias = 1'b1;
      bias = 32'sd123456;
      a = 8'sd10;
      w = 8'sd20;
      zp_in = -8'sd5;
      out_ready = 1'b0;
      @(posedge clk);
      @(negedge clk);
      if (out_valid !== 1'b1 || in_ready !== 1'b0 || acc !== 32'sd123456)
        fail_stop("load_bias transfer or stall handshake failed");
      // Assert reset while stalled with valid output.
      rst_n = 1'b0;
      in_valid = 1'b0;
      @(posedge clk);
      @(negedge clk);
      if (out_valid !== 1'b0 || acc !== '0)
        fail_stop("synchronous reset did not flush acc and out_valid");
      out_ready = 1'b1;
      rst_n = 1'b1;
    end
  endtask

  string vec_path = "out/s1/mac.mem";
  int fd;
  string raw_line, line;
  logic [31:0] header_n;
  logic [95:0] row_bits;
  int row_idx = 0;
  int load_cnt = 0;
  int mac_cnt = 0;
  int mismatches = 0;
  int checked = 0;
  int stall_cycles = 0;
  int bubble_cycles = 0;
  int drain_cycles = 0;
  int cycle = 0;
  bit held_valid = 1'b0;
  logic signed [ACC_W-1:0] held_acc = '0;

  task automatic check_output_beat();
    exp_item_t exp_item;
    begin
      if (held_valid && (out_valid !== 1'b1 || acc !== held_acc))
        fail_stop("output acc changed or dropped while stalled (out_valid && !out_ready)");
      if (out_valid && out_ready) begin
        if (sb.size() == 0)
          fail_stop("unexpected out_valid beat with empty scoreboard");
        exp_item = sb.pop_front();
        checked++;
        if (acc !== exp_item.exp_acc) begin
          mismatches++;
          if (mismatches <= 10)
            $display("MISMATCH row=%0d load=%0d rtl=%0d golden=%0d",
                     exp_item.idx, exp_item.load, $signed(acc), $signed(exp_item.exp_acc));
        end
        held_valid = 1'b0;
      end else if (out_valid && !out_ready) begin
        held_valid = 1'b1;
        held_acc = acc;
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
    if (!is_hex_str(line, 8) || $sscanf(line, "%h", header_n) != 1 || header_n == 0 || (header_n % DOT_LEN) != 0)
      fail_stop($sformatf("invalid header '%s' in '%s'", line, vec_path));

    while (!$feof(fd)) begin
      if ($fgets(raw_line, fd) == 0) break;
      line = trim_line(raw_line);
      if (line.len() == 0)
        fail_stop($sformatf("unexpected blank line after row %0d in '%s'", row_idx, vec_path));
      if (!is_hex_str(line, 24) || $sscanf(line, "%h", row_bits) != 1)
        fail_stop($sformatf("malformed row %0d ('%s') in '%s'", row_idx, line, vec_path));

      row_idx++;
      while (1) begin
        @(negedge clk);
        cycle++;
        out_ready = ((cycle % 19) != 0);
        if (!out_ready) stall_cycles++;

        if ((cycle % 11) == 0) begin
          in_valid = 1'b0;
          bubble_cycles++;
        end else begin
          in_valid  = 1'b1;
          load_bias = row_bits[88];
          bias      = row_bits[87:56];
          a         = row_bits[55:48];
          w         = row_bits[47:40];
          zp_in     = row_bits[39:32];
        end

        @(posedge clk);
        check_output_beat();
        if (in_valid && in_ready) begin
          exp_item_t item;
          item.idx = row_idx - 1;
          item.load = load_bias;
          item.exp_acc = row_bits[31:0];
          sb.push_back(item);
          if (load_bias) load_cnt++;
          else           mac_cnt++;
          #1;
          check_stall_in_ready();
          break;
        end
        #1;
        check_stall_in_ready();
      end
    end
    $fclose(fd);

    drain_cycles = 0;
    while (sb.size() > 0 || out_valid) begin
      drain_cycles++;
      if (drain_cycles > 64)
        fail_stop($sformatf("drain timeout: sb.size()=%0d out_valid=%0b", sb.size(), out_valid));
      @(negedge clk);
      in_valid = 1'b0;
      cycle++;
      out_ready = ((cycle % 5) != 0);
      if (!out_ready) stall_cycles++;
      @(posedge clk);
      check_output_beat();
      #1;
      check_stall_in_ready();
    end

    if (row_idx != DIRECTED_ROWS + (int'(header_n) / DOT_LEN) * (DOT_LEN + 1))
      fail_stop($sformatf("row count %0d != expected %0d (header_n=%0d)",
                          row_idx, DIRECTED_ROWS + (int'(header_n) / DOT_LEN) * (DOT_LEN + 1), header_n));
    if (checked != row_idx)
      fail_stop($sformatf("checked %0d != row count %0d", checked, row_idx));
    if (mismatches != 0)
      fail_stop($sformatf("%0d mismatches across %0d vectors", mismatches, checked));

    $display("tb_mac_unit: PASS (%0d vectors: %0d load_bias, %0d mac; stalls=%0d bubbles=%0d; 0 mismatches)",
             checked, load_cnt, mac_cnt, stall_cycles, bubble_cycles);
    $finish;
  end
endmodule
