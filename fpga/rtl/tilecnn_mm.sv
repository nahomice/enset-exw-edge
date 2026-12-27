// Platform Designer adapter, single clock. CSR offsets are words; the 32-bit
// Avalon data master uses byte addresses and at most one outstanding read.
// Accept only full-word CSR accesses. No bursts, no implicit DDR addresses.
// Batch latency includes memory stalls. Core input is signed HWC, low byte first.
module tilecnn_mm #(
  parameter ROM_DIR = "out/roms_p8"
) (
  input  logic clk, rst_n,
  input  logic [2:0] avs_address,
  input  logic avs_read, avs_write,
  input  logic [31:0] avs_writedata,
  output logic [31:0] avs_readdata,
  output logic [31:0] avm_address, avm_writedata,
  output logic avm_read, avm_write,
  input  logic avm_waitrequest, avm_readdatavalid,
  input  logic [31:0] avm_readdata
);
  typedef enum logic [2:0] {IDLE, START, REQUEST, RECEIVE, FEED, COMPUTE, STORE} state_t;
  state_t state;
  logic [31:0] src, dst, count, cycles, rd_ptr, wr_ptr, remaining, word_data, result;
  logic [12:0] words_left;
  logic [1:0] lane;
  logic ready, complete, error, finished;
  logic signed [7:0] logits [3];
  wire busy = state != IDLE;
  wire [32:0] end_src = {1'b0, src} + 33'd27648 * count[11:0];
  wire [32:0] end_dst = {1'b0, dst} + 33'd4 * count[11:0];
  wire bad_request = count == 0 || count > 4095 || |src[1:0] || |dst[1:0]
                    || end_src[32] || end_dst[32] || (end_src > {1'b0,dst} && end_dst > {1'b0,src});

  tilecnn_top #(.P(8), .ROM_DIR(ROM_DIR)) core (
    .clk(clk), .rst_n(rst_n), .start(state == START), .in_valid(state == FEED),
    .in_ready(ready), .in_data(word_data[7:0]), .busy(), .done(complete),
    .logits(logits), .cycles()
  );

  always_comb begin
    avs_readdata = '0;
    if (avs_read) begin
      case (avs_address)
        0: avs_readdata = 32'h0001_0000;
        2: avs_readdata = {29'b0, error, finished, busy};
        3: avs_readdata = src;
        4: avs_readdata = count;
        5: avs_readdata = dst;
        6: avs_readdata = cycles;
        default: avs_readdata = '0;
      endcase
    end
  end
  assign avm_read = state == REQUEST;
  assign avm_write = state == STORE;
  assign avm_address = avm_write ? wr_ptr : rd_ptr;
  assign avm_writedata = result;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state <= IDLE;
      src <= '0;
      dst <= '0;
      count <= '0;
      cycles <= '0;
      error <= 0;
      finished <= 0;
    end else begin
      if (busy) begin
        if (&cycles) error <= 1;
        else cycles <= cycles + 1'b1;
      end
      case (state)
        IDLE: if (avs_write) begin
          case (avs_address)
            1: begin
              if (avs_writedata[1]) begin
                error <= 0;
                finished <= 0;
                cycles <= 0;
              end else if (avs_writedata[0]) begin
                error <= bad_request;
                finished <= 0;
                cycles <= 0;
                if (!bad_request) begin
                  rd_ptr <= src;
                  wr_ptr <= dst;
                  remaining <= count;
                  state <= START;
                end
              end
            end
            3: src <= avs_writedata;
            4: count <= avs_writedata;
            5: dst <= avs_writedata;
            default: ;
          endcase
        end
        START: begin
          lane <= 0;
          words_left <= 13'd6912;
          state <= REQUEST;
        end
        REQUEST: if (!avm_waitrequest) begin
          rd_ptr <= rd_ptr + 4;
          if (avm_readdatavalid) begin
            word_data <= avm_readdata;
            state <= FEED;
          end else state <= RECEIVE;
        end
        RECEIVE: if (avm_readdatavalid) begin
          word_data <= avm_readdata;
          state <= FEED;
        end
        FEED: if (ready) begin
          word_data <= word_data >> 8;
          lane <= lane + 1'b1;
          if (lane == 3) begin
            words_left <= words_left - 1'b1;
            state <= words_left == 1 ? COMPUTE : REQUEST;
          end
        end
        COMPUTE: if (complete) begin
          result <= {8'b0, logits[2], logits[1], logits[0]};
          state <= STORE;
        end
        STORE: if (!avm_waitrequest) begin
          wr_ptr <= wr_ptr + 4;
          remaining <= remaining - 1'b1;
          if (remaining == 1) begin
            finished <= 1;
            state <= IDLE;
          end else state <= START;
        end
        default: begin
          state <= IDLE;
          error <= 1;
        end
      endcase
    end
  end
endmodule
