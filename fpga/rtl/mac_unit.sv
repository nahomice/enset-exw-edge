// One signed MAC lane, matching exw.golden.GoldenModel._conv and forward_int8 (FC).
// DATA_W signed inputs, ACC_W signed state; legal dot products fit ACC_W.
// A load_bias transfer replaces state. Each other transfer adds (a - zp_in) * w.
// Every accepted input produces a partial sum; latency 1 cycle, II 1 when ready.
// Hold input until in_valid && in_ready. Hold output until out_valid && out_ready.
// Active-low synchronous reset flushes the outstanding sum and clears state.
module mac_unit #(
  parameter int DATA_W = 8,
  parameter int ACC_W = 32
) (
  input  logic                     clk,
  input  logic                     rst_n,
  input  logic                     in_valid,
  output logic                     in_ready,
  input  logic                     load_bias,
  input  logic signed [ACC_W-1:0]  bias,
  input  logic signed [DATA_W-1:0] a,
  input  logic signed [DATA_W-1:0] w,
  input  logic signed [DATA_W-1:0] zp_in,
  output logic                     out_valid,
  input  logic                     out_ready,
  output logic signed [ACC_W-1:0]  acc
);
  logic signed [DATA_W:0] a_off;
  logic signed [2*DATA_W:0] product;

  assign in_ready = !out_valid || out_ready;
  assign a_off = $signed({a[DATA_W-1], a}) - $signed({zp_in[DATA_W-1], zp_in});
  assign product = a_off * w;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      acc <= '0;
      out_valid <= 1'b0;
    end else if (in_ready) begin
      out_valid <= in_valid;
      if (in_valid) begin
        if (load_bias) acc <= bias;
        else           acc <= acc + product;
      end
    end
  end
endmodule
