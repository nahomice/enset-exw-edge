// Signed fixed-point requantizer for exw.golden.requantize and requantize_single.
// ACC_W-bit accumulator and Q(ACC_W-1) multiplier; DATA_W-bit zero point and clamps.
// SHIFT_W holds a signed exponent in [-(ACC_W-1), ACC_W-1], including zero.
// Latency 3 enabled cycles, II 1. Transfers at rising edges with valid && ready.
// Backpressure freezes every stage, including the per-sample mode and clamp limits.
// Active-low synchronous reset discards all pending samples.
module requantize #(
  parameter int ACC_W = 32,
  parameter int DATA_W = 8,
  parameter int SHIFT_W = 32
) (
  input  logic                      clk, rst_n,
  input  logic                      in_valid,
  output logic                      in_ready,
  input  logic signed [ACC_W-1:0]   acc, mult,
  input  logic signed [SHIFT_W-1:0] shift,
  input  logic                      single_round,
  input  logic signed [DATA_W-1:0]  zp_out, clamp_lo, clamp_hi,
  output logic                      out_valid,
  input  logic                      out_ready,
  output logic signed [DATA_W-1:0]  y
);
  localparam int W = 2 * ACC_W;
  localparam int FRAC = ACC_W - 1;
  localparam int COUNT_W = $clog2(W);
  typedef logic signed [W-1:0] wide_t;
  localparam wide_t ONE = 1;
  localparam wide_t MIN_ACC = -(ONE <<< FRAC);
  localparam wide_t MAX_ACC = (ONE <<< FRAC) - ONE;

  function automatic wide_t sat_acc(input wide_t x);
    if (x > MAX_ACC)      sat_acc = MAX_ACC;
    else if (x < MIN_ACC) sat_acc = MIN_ACC;
    else                  sat_acc = x;
  endfunction

  // Same nudge and signed truncation toward zero as golden._srdhm.
  function automatic wide_t high_mul(input wide_t prod);
    wide_t half_unit, num, mag;
    begin
      half_unit = ONE <<< (FRAC-1);
      num = prod + ((prod < 0) ? ONE - half_unit : half_unit);
      mag = (num < 0) ? -num : num;
      high_mul = sat_acc((num < 0) ? -(mag >>> FRAC) : (mag >>> FRAC));
    end
  endfunction

  // Both golden._rdbpot and the FC final shift round magnitude ties away from zero.
  function automatic wide_t round_away(input wide_t x, input logic [COUNT_W-1:0] count);
    wide_t mag, rounded;
    begin
      mag = (x < 0) ? -x : x;
      rounded = (count == 0) ? mag : (mag + (ONE <<< (count - 1'b1))) >>> count;
      round_away = (x < 0) ? -rounded : rounded;
    end
  endfunction

  logic valid1, valid2, single1, single2;
  logic [COUNT_W-1:0] count1, count2;
  logic signed [ACC_W-1:0] a1, m1;
  logic signed [DATA_W-1:0] zp1, lo1, hi1, zp2, lo2, hi2;
  wide_t product2, rounded_value, shifted_input, with_offset;

  assign in_ready = !out_valid || out_ready;
  assign shifted_input = wide_t'(acc) <<< ((shift > 0) ? shift[COUNT_W-1:0] : '0);
  assign rounded_value = round_away(single2 ? product2 : high_mul(product2), count2);
  assign with_offset = rounded_value + wide_t'(zp2);

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      valid1 <= 1'b0;
      valid2 <= 1'b0;
      out_valid <= 1'b0;
      y <= '0;
    end else if (in_ready) begin
      // Pre-shift saturates only in double mode. FC keeps the original accumulator.
      valid1 <= in_valid;
      a1 <= single_round ? wide_t'(acc) : sat_acc(shifted_input);
      m1 <= mult;
      count1 <= single_round ? FRAC - $signed(shift) : ((shift < 0) ? -$signed(shift) : 0);
      single1 <= single_round;
      zp1 <= zp_out;
      lo1 <= clamp_lo;
      hi1 <= clamp_hi;

      valid2 <= valid1;
      product2 <= a1 * m1;
      count2 <= count1;
      single2 <= single1;
      zp2 <= zp1;
      lo2 <= lo1;
      hi2 <= hi1;

      out_valid <= valid2;
      if (with_offset < wide_t'(lo2))      y <= lo2;
      else if (with_offset > wide_t'(hi2)) y <= hi2;
      else                                 y <= with_offset[DATA_W-1:0];
    end
  end
endmodule
