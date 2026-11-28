`timescale 1ns/1ps
// Preserving this small RAM boundary prevents DSP input register absorption
// from converting the synchronous read port into distributed RAM.
(* keep_hierarchy = "yes" *)
module int8_x_buffer (
    input wire clk,
    input wire we, input wire [8:0] waddr,
    input wire [31:0] wdata, input wire [3:0] wstrb,
    input wire re, input wire [8:0] raddr,
    output reg [31:0] rdata
);
    (* ram_style = "block" *) reg [31:0] mem [0:511];
    integer b;
    always @(posedge clk) begin
        if (we) for (b=0;b<4;b=b+1)
            if (wstrb[b]) mem[waddr][8*b +: 8] <= wdata[8*b +: 8];
    end
    always @(posedge clk) begin
        if (re) rdata <= mem[raddr];
    end
endmodule
