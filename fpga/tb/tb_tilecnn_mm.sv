`timescale 1ns/1ps
// Synthetic bus only: variable response delays and master wait states, two S0 tiles.
module tb_tilecnn_mm;
  logic clk=0, rst_n=0, avs_write=0, avs_read=0;
  logic [2:0] avs_address;
  logic [31:0] avs_writedata, avs_readdata, avm_address, avm_writedata, avm_readdata;
  logic avm_read, avm_write, avm_waitrequest, avm_readdatavalid;
  tilecnn_mm dut(.*);
  always #5 clk = ~clk;
  logic [7:0] x0 [0:27647], x1 [0:27647], y0 [0:2], y1 [0:2];
  int ticks=0, reads=0, writes=0, delay_count=0, stalls=0;
  bit stalled=0, last_write;
  logic [31:0] last_addr, last_data;
  assign avm_waitrequest = (ticks % 7 == 0) || (avm_write && !stalled);
  always @(posedge clk) begin
    ticks <= ticks + 1;
    if (ticks > 3000000) $fatal(1,"timeout");
    if (stalled && (!(avm_write || avm_read) || avm_write != last_write || avm_address != last_addr
                    || (avm_write && avm_writedata !== last_data))) $fatal(1,"master changed while stalled");
    stalled <= (avm_write || avm_read) && avm_waitrequest;
    last_write <= avm_write;
    last_addr <= avm_address;
    last_data <= avm_writedata;
    if ((avm_write || avm_read) && avm_waitrequest) stalls <= stalls + 1;
    avm_readdatavalid <= 0;
    if (delay_count > 0) begin
      delay_count <= delay_count-1;
      avm_readdatavalid <= delay_count == 1;
    end
    if (avm_read && !avm_waitrequest) begin
      if (delay_count != 0 || avm_address !== 32'h1000 + reads*4) $fatal(1,"read sequencing");
      for (int j=0;j<4;j++)
        avm_readdata[8*j+:8] <= reads<6912 ? x0[reads*4+j] : x1[(reads-6912)*4+j];
      reads <= reads + 1;
      delay_count <= 1 + reads % 3;
    end
    if (avm_write && !avm_waitrequest) begin
      if (avm_address !== 32'h10000 + writes*4 || reads != (writes+1)*6912) $fatal(1,"write sequencing");
      if (avm_writedata !== (writes==0 ? {8'h00,y0[2],y0[1],y0[0]} : {8'h00,y1[2],y1[1],y1[0]}))
        $fatal(1,"logit mismatch at tile %0d",writes);
      writes <= writes+1;
    end
  end
  task automatic wr(input logic [2:0] addr, input logic [31:0] value);
    @(negedge clk);
    avs_write=1; avs_address=addr; avs_writedata=value;
    @(negedge clk);
    avs_write=0; avs_address=2;
  endtask
  initial begin
    $readmemh("out/golden/tile_000_input.mem", x0);
    $readmemh("out/golden/tile_001_input.mem", x1);
    $readmemh("out/golden/tile_000_logits.mem", y0);
    $readmemh("out/golden/tile_001_logits.mem", y1);
    repeat(4) @(negedge clk);
    rst_n=1; avs_read=1; avs_address=0;
    @(posedge clk);
    if (avs_readdata !== 32'h00010000) $fatal(1,"bad version");
    wr(1,1); @(posedge clk);
    if (avs_readdata !== 4) $fatal(1,"zero-length accepted");
    wr(3,'h1000); wr(4,2); wr(5,'h1004); wr(1,1); @(posedge clk);
    if (avs_readdata !== 4) $fatal(1,"overlap accepted");
    wr(1,2); wr(5,'h10000); wr(1,1); @(posedge clk);
    if (avs_readdata !== 1) $fatal(1,"missing busy status");
    while (avs_readdata==1) @(posedge clk);
    if (avs_readdata!==2 || writes!=2 || reads!=13824 || stalls==0) $fatal(1,"bad batch");
    @(negedge clk); avs_address=6; @(posedge clk);
    if (avs_readdata<2*873829) $fatal(1,"invalid cycle count");
    $display("tb_tilecnn_mm: PASS (2 tiles, %0d stalls, %0d simulation cycles, 0 mismatches)",stalls,avs_readdata);
    $finish;
  end
endmodule
