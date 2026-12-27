// Signed fixed-point requantizer for exw.golden.requantize and requantize_single.
// ACC_W-bit accumulator and Q(ACC_W-1) multiplier; DATA_W-bit zero point and clamps.
// SHIFT_W holds a signed exponent in [-(ACC_W-1), ACC_W-1], including zero.
// Latency 6 enabled cycles, II 1. Transfers at rising edges with valid && ready.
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

  // Arithmetic shift floors, unlike C truncation. Adding half before flooring
  // is equivalent to golden._srdhm's sign-dependent nudge and truncation.
  function automatic wide_t high_mul(input wide_t prod);
    high_mul = sat_acc((prod + (ONE <<< (FRAC-1))) >>> FRAC);
  endfunction

  logic [4:0] pending;
  logic single1, single2;
  logic [COUNT_W-1:0] count1, count2, count3, count4;
  logic signed [ACC_W-1:0] a1, m1;
  logic signed [DATA_W-1:0] zp [1:5], lo [1:5], hi [1:5];
  wide_t product2, scaled3, biased4, rounded5, shifted_input, with_offset;

  assign in_ready = !out_valid || out_ready;
  assign shifted_input = wide_t'(acc) <<< ((shift > 0) ? shift[COUNT_W-1:0] : '0);
  assign with_offset = rounded5 + wide_t'(zp[5]);

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      pending <= '0;
      out_valid <= 1'b0;
      y <= '0;
    end else if (in_ready) begin
      // Pre-shift saturates only in double mode. FC keeps the original accumulator.
      pending <= {pending[3:0], in_valid};
      out_valid <= pending[4];
      a1 <= single_round ? wide_t'(acc) : sat_acc(shifted_input);
      m1 <= mult;
      count1 <= single_round ? FRAC - $signed(shift) : ((shift < 0) ? -$signed(shift) : 0);
      single1 <= single_round;
      zp[1] <= zp_out;
      lo[1] <= clamp_lo;
      hi[1] <= clamp_hi;
      for (int i = 2; i <= 5; i++) begin
        zp[i] <= zp[i-1];
        lo[i] <= lo[i-1];
        hi[i] <= hi[i-1];
      end

      product2 <= a1 * m1;
      count2 <= count1;
      single2 <= single1;
      scaled3 <= single2 ? product2 : high_mul(product2);
      count3 <= count2;
      // For negative values subtract 1 from the bias so ties round away from zero.
      if (count3 == 0) biased4 <= scaled3;
      else biased4 <= scaled3 + (ONE <<< (count3 - 1'b1)) - ((scaled3 < 0) ? ONE : wide_t'(0));
      count4 <= count3;
      rounded5 <= biased4 >>> count4;

      if (with_offset < wide_t'(lo[5]))      y <= lo[5];
      else if (with_offset > wide_t'(hi[5])) y <= hi[5];
      else                                 y <= with_offset[DATA_W-1:0];
    end
  end
endmodule
