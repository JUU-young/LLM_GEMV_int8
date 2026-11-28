`timescale 1ns / 1ps
// Four signed INT8 multipliers, synchronous x BRAM, INT32 group sums.
// All interfaces use clk. Reset cancels a job; x memory is not reset.
module int8_gemv_core (
    input wire clk, input wire rst_n,
    input wire start, input wire clear_status,
    input wire [31:0] cfg_rows, cfg_cols, cfg_group,
    input wire cfg_interleaved,
    input wire x_we, input wire [8:0] x_addr,
    input wire [31:0] x_wdata, input wire [3:0] x_wstrb,
    input wire [31:0] s_data, input wire [3:0] s_keep,
    input wire s_valid, output wire s_ready, input wire s_last,
    output reg [31:0] m_data, output wire [3:0] m_keep,
    output reg m_valid, input wire m_ready, output reg m_last,
    output reg busy, output reg done, output reg [31:0] error_code,
    output reg [31:0] cycles, input_words, output_words
);
    wire [31:0] x_q;
    reg [31:0] w_q;
    reg [3:0] lane_mask;
    reg [14:0] rows, row;
    reg [11:0] cols;
    reg [9:0] words_per_row, word_index;
    reg [6:0] groups_per_row, scales_left;
    reg group32, interleaved, all_input, all_output;
    reg v0, v1, v2, end0, end1, end2, last0, last1, last2;
    (* use_dsp = "yes" *) reg signed [15:0] p0, p1, p2, p3;
    (* use_dsp = "no" *) reg signed [17:0] sum_q;
    reg signed [31:0] acc;
    wire advance = !m_valid || m_ready;
    wire take = s_valid && s_ready;
    wire weight_take = take && (scales_left == 0);
    wire row_end = (word_index == words_per_row - 1'b1);
    wire group_end = row_end || (group32 ? (&word_index[2:0]) : (&word_index[3:0]));
    wire final_row = (row == rows - 1'b1);
    wire expected_last = final_row && (interleaved ? (scales_left == 1) : row_end);
    (* use_dsp = "no" *) wire signed [16:0] pair01 = {p0[15],p0} + {p1[15],p1};
    (* use_dsp = "no" *) wire signed [16:0] pair23 = {p2[15],p2} + {p3[15],p3};
    wire signed [31:0] total = acc + {{14{sum_q[17]}},sum_q};
    assign s_ready = busy && !all_input && advance;
    assign m_keep = 4'hf;
    // The host must load all ceil(C/4) words before START.
    int8_x_buffer x_buffer (.clk(clk), .we(x_we && !busy), .waddr(x_addr),
        .wdata(x_wdata), .wstrb(x_wstrb), .re(weight_take),
        .raddr(word_index[8:0]), .rdata(x_q));

    always @(posedge clk) begin
        if (!rst_n) begin
            busy <= 0; done <= 0; error_code <= 0;
            cycles <= 0; input_words <= 0; output_words <= 0;
            m_valid <= 0; m_last <= 0; m_data <= 0;
            v0 <= 0; v1 <= 0; v2 <= 0;
            end0 <= 0; end1 <= 0; end2 <= 0;
            last0 <= 0; last1 <= 0; last2 <= 0;
            rows <= 0; row <= 0; cols <= 0; word_index <= 0;
            words_per_row <= 0; groups_per_row <= 0; scales_left <= 0;
            group32 <= 0; interleaved <= 0; all_input <= 0; all_output <= 0;
            acc <= 0; sum_q <= 0; p0 <= 0; p1 <= 0; p2 <= 0; p3 <= 0;
            lane_mask <= 0; w_q <= 0;
        end else begin
            if (clear_status && !busy) begin done <= 0; error_code <= 0; end
            if (start && !busy) begin
                done <= 0; error_code <= 0;
                cycles <= 0; input_words <= 0; output_words <= 0;
                row <= 0; word_index <= 0; scales_left <= 0;
                all_input <= 0; all_output <= 0; acc <= 0;
                v0 <= 0; v1 <= 0; v2 <= 0; m_valid <= 0; m_last <= 0;
                if (cfg_rows < 1 || cfg_rows > 32000 || cfg_cols < 1 || cfg_cols > 2048 ||
                    (cfg_group != 32 && cfg_group != 64)) begin
                    busy <= 0; done <= 1; error_code <= 32'h1;
                end else begin
                    busy <= 1;
                    rows <= cfg_rows[14:0]; cols <= cfg_cols[11:0];
                    words_per_row <= (cfg_cols + 3) >> 2;
                    groups_per_row <= (cfg_group == 32) ? ((cfg_cols + 31) >> 5) : ((cfg_cols + 63) >> 6);
                    group32 <= (cfg_group == 32); interleaved <= cfg_interleaved;
                end
            end else if (busy) begin
                cycles <= cycles + 1'b1;
                if (m_valid && m_ready) begin
                    output_words <= output_words + 1'b1;
                    if (m_last) all_output <= 1;
                end
                if (all_input && (all_output || (m_valid && m_ready && m_last))) begin
                    busy <= 0; done <= 1;
                end
                if (advance) begin
                    m_valid <= 0;
                    v0 <= weight_take; v1 <= v0; v2 <= v1;
                    end1 <= end0; end2 <= end1; last1 <= last0; last2 <= last1;
                    if (weight_take) begin
                        w_q <= s_data;
                        lane_mask[0] <= ({word_index,2'b00} < cols);
                        lane_mask[1] <= ({word_index,2'b00} + 12'd1 < cols);
                        lane_mask[2] <= ({word_index,2'b00} + 12'd2 < cols);
                        lane_mask[3] <= ({word_index,2'b00} + 12'd3 < cols);
                        end0 <= group_end; last0 <= row_end && final_row;
                    end
                    if (v0) begin
                        p0 <= lane_mask[0] ? $signed(w_q[7:0]) * $signed(x_q[7:0]) : 16'sd0;
                        p1 <= lane_mask[1] ? $signed(w_q[15:8]) * $signed(x_q[15:8]) : 16'sd0;
                        p2 <= lane_mask[2] ? $signed(w_q[23:16]) * $signed(x_q[23:16]) : 16'sd0;
                        p3 <= lane_mask[3] ? $signed(w_q[31:24]) * $signed(x_q[31:24]) : 16'sd0;
                    end
                    if (v1) sum_q <= {pair01[16],pair01} + {pair23[16],pair23};
                    if (v2) begin
                        if (end2) begin
                            m_data <= total; m_valid <= 1; m_last <= last2; acc <= 0;
                        end else acc <= total;
                    end
                end
                if (take) begin
                    input_words <= input_words + 1'b1;
                    // Sticky errors: continue count-based processing to avoid wedging
                    // a full-length packet. A truncated packet needs host timeout/reset.
                    if (s_last != expected_last) error_code[1] <= 1;
                    if (s_keep != 4'hf) error_code[2] <= 1;
                    if (scales_left != 0) begin
                        scales_left <= scales_left - 1'b1;
                        if (scales_left == 1) begin
                            if (final_row) all_input <= 1;
                            else row <= row + 1'b1;
                        end
                    end else if (row_end) begin
                        word_index <= 0;
                        if (interleaved) scales_left <= groups_per_row;
                        else if (final_row) all_input <= 1;
                        else row <= row + 1'b1;
                    end else word_index <= word_index + 1'b1;
                end
            end else if (m_valid && m_ready) m_valid <= 0;
        end
    end
endmodule
