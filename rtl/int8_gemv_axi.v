`timescale 1ns / 1ps
// Vivado top-level IP. AXI4-Lite AW and W are independently buffered.
module int8_gemv_axi (
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 aclk CLK", X_INTERFACE_PARAMETER = "XIL_INTERFACENAME aclk, ASSOCIATED_BUSIF S_AXI:S_AXIS_W:M_AXIS_Y, ASSOCIATED_RESET aresetn, FREQ_HZ 100000000" *)
    input wire aclk,
    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 aresetn RST", X_INTERFACE_PARAMETER = "XIL_INTERFACENAME aresetn, POLARITY ACTIVE_LOW" *)
    input wire aresetn,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI AWADDR", X_INTERFACE_PARAMETER = "XIL_INTERFACENAME S_AXI, PROTOCOL AXI4LITE, DATA_WIDTH 32, ADDR_WIDTH 13, READ_WRITE_MODE READ_WRITE" *)
    input wire [12:0] s_axi_awaddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI AWPROT" *) input wire [2:0] s_axi_awprot,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI AWVALID" *) input wire s_axi_awvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI AWREADY" *) output wire s_axi_awready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI WDATA" *) input wire [31:0] s_axi_wdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI WSTRB" *) input wire [3:0] s_axi_wstrb,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI WVALID" *) input wire s_axi_wvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI WREADY" *) output wire s_axi_wready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI BRESP" *) output reg [1:0] s_axi_bresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI BVALID" *) output reg s_axi_bvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI BREADY" *) input wire s_axi_bready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI ARADDR" *) input wire [12:0] s_axi_araddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI ARPROT" *) input wire [2:0] s_axi_arprot,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI ARVALID" *) input wire s_axi_arvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI ARREADY" *) output wire s_axi_arready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI RDATA" *) output reg [31:0] s_axi_rdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI RRESP" *) output reg [1:0] s_axi_rresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI RVALID" *) output reg s_axi_rvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI RREADY" *) input wire s_axi_rready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 S_AXIS_W TDATA", X_INTERFACE_PARAMETER = "XIL_INTERFACENAME S_AXIS_W, TDATA_NUM_BYTES 4, HAS_TKEEP 1, HAS_TLAST 1" *) input wire [31:0] s_axis_w_tdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 S_AXIS_W TKEEP" *) input wire [3:0] s_axis_w_tkeep,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 S_AXIS_W TVALID" *) input wire s_axis_w_tvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 S_AXIS_W TREADY" *) output wire s_axis_w_tready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 S_AXIS_W TLAST" *) input wire s_axis_w_tlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 M_AXIS_Y TDATA", X_INTERFACE_PARAMETER = "XIL_INTERFACENAME M_AXIS_Y, TDATA_NUM_BYTES 4, HAS_TKEEP 1, HAS_TLAST 1" *) output wire [31:0] m_axis_y_tdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 M_AXIS_Y TKEEP" *) output wire [3:0] m_axis_y_tkeep,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 M_AXIS_Y TVALID" *) output wire m_axis_y_tvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 M_AXIS_Y TREADY" *) input wire m_axis_y_tready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 M_AXIS_Y TLAST" *) output wire m_axis_y_tlast,
    (* X_INTERFACE_INFO = "xilinx.com:signal:interrupt:1.0 irq INTERRUPT", X_INTERFACE_PARAMETER = "XIL_INTERFACENAME irq, SENSITIVITY LEVEL_HIGH" *) output wire irq
);
    reg aw_pending, w_pending;
    reg [12:0] aw_addr;
    reg [31:0] w_data;
    reg [3:0] w_strb;
    reg [31:0] rows_reg, cols_reg, group_reg, mode_reg, irq_reg;
    reg start_pulse, reset_pulse, clear_pulse;
    wire busy, done;
    wire [31:0] errors, cycles, in_words, out_words;
    wire locked = busy || start_pulse || reset_pulse;
    wire wr_commit = aw_pending && w_pending && !s_axi_bvalid;
    wire aligned = (aw_addr[1:0] == 0);
    wire x_range = (aw_addr >= 13'h1000 && aw_addr < 13'h1800);
    assign s_axi_awready = !aw_pending && !s_axi_bvalid;
    assign s_axi_wready = !w_pending && !s_axi_bvalid;
    assign s_axi_arready = !s_axi_rvalid;
    assign irq = irq_reg[0] && done;

    function [31:0] merge_bytes;
        input [31:0] old_value, new_value;
        input [3:0] enables;
        integer k;
        begin
            merge_bytes = old_value;
            for (k=0;k<4;k=k+1)
                if (enables[k]) merge_bytes[8*k +: 8] = new_value[8*k +: 8];
        end
    endfunction

    int8_gemv_core core (
        .clk(aclk), .rst_n(aresetn && !reset_pulse),
        .start(start_pulse), .clear_status(clear_pulse),
        .cfg_rows(rows_reg), .cfg_cols(cols_reg), .cfg_group(group_reg),
        .cfg_interleaved(mode_reg[0]),
        .x_we(wr_commit && aligned && x_range && !locked),
        .x_addr(aw_addr[10:2]), .x_wdata(w_data), .x_wstrb(w_strb),
        .s_data(s_axis_w_tdata), .s_keep(s_axis_w_tkeep),
        .s_valid(s_axis_w_tvalid), .s_ready(s_axis_w_tready), .s_last(s_axis_w_tlast),
        .m_data(m_axis_y_tdata), .m_keep(m_axis_y_tkeep),
        .m_valid(m_axis_y_tvalid), .m_ready(m_axis_y_tready), .m_last(m_axis_y_tlast),
        .busy(busy), .done(done), .error_code(errors), .cycles(cycles),
        .input_words(in_words), .output_words(out_words)
    );

    always @(posedge aclk) begin
        if (!aresetn) begin
            aw_pending <= 0; w_pending <= 0; aw_addr <= 0; w_data <= 0; w_strb <= 0;
            s_axi_bvalid <= 0; s_axi_bresp <= 0;
            s_axi_rvalid <= 0; s_axi_rdata <= 0; s_axi_rresp <= 0;
            rows_reg <= 0; cols_reg <= 0; group_reg <= 64; mode_reg <= 0; irq_reg <= 0;
            start_pulse <= 0; reset_pulse <= 0; clear_pulse <= 0;
        end else begin
            start_pulse <= 0; reset_pulse <= 0; clear_pulse <= 0;
            if (s_axi_awvalid && s_axi_awready) begin aw_addr <= s_axi_awaddr; aw_pending <= 1; end
            if (s_axi_wvalid && s_axi_wready) begin w_data <= s_axi_wdata; w_strb <= s_axi_wstrb; w_pending <= 1; end
            if (s_axi_bvalid && s_axi_bready) s_axi_bvalid <= 0;
            if (wr_commit) begin
                aw_pending <= 0; w_pending <= 0;
                s_axi_bvalid <= 1; s_axi_bresp <= 0;
                if (!aligned) s_axi_bresp <= 2'b10;
                else if (x_range) begin
                    if (locked) s_axi_bresp <= 2'b10;
                end else case (aw_addr)
                    13'h0000: if (w_strb[0]) begin
                        if (w_data[1]) reset_pulse <= 1;
                        else if (locked && (w_data[0] || w_data[2])) s_axi_bresp <= 2'b10;
                        else begin start_pulse <= w_data[0]; clear_pulse <= w_data[2]; end
                    end
                    13'h0008: if (locked) s_axi_bresp <= 2'b10; else rows_reg <= merge_bytes(rows_reg,w_data,w_strb);
                    13'h000c: if (locked) s_axi_bresp <= 2'b10; else cols_reg <= merge_bytes(cols_reg,w_data,w_strb);
                    13'h0010: if (locked) s_axi_bresp <= 2'b10; else group_reg <= merge_bytes(group_reg,w_data,w_strb);
                    13'h0014: if (locked) s_axi_bresp <= 2'b10; else mode_reg <= merge_bytes(mode_reg,w_data,w_strb);
                    13'h001c: irq_reg <= merge_bytes(irq_reg,w_data,w_strb);
                    default: s_axi_bresp <= 2'b10;
                endcase
            end
            if (s_axi_rvalid && s_axi_rready) s_axi_rvalid <= 0;
            if (s_axi_arvalid && s_axi_arready) begin
                s_axi_rvalid <= 1; s_axi_rresp <= 0;
                case (s_axi_araddr)
                    13'h0000: s_axi_rdata <= 0;
                    13'h0004: s_axi_rdata <= {29'd0,(|errors),done,busy};
                    13'h0008: s_axi_rdata <= rows_reg;
                    13'h000c: s_axi_rdata <= cols_reg;
                    13'h0010: s_axi_rdata <= group_reg;
                    13'h0014: s_axi_rdata <= mode_reg;
                    13'h0018: s_axi_rdata <= errors;
                    13'h001c: s_axi_rdata <= irq_reg;
                    13'h0020: s_axi_rdata <= cycles;
                    13'h0024: s_axi_rdata <= in_words;
                    13'h0028: s_axi_rdata <= out_words;
                    13'h002c: s_axi_rdata <= 32'h00010000;
                    default: begin s_axi_rdata <= 0; s_axi_rresp <= 2'b10; end
                endcase
            end
        end
    end
endmodule
