//=============================================================================
// tb_core.v — int8_gemv_core(친구 설계) 검증 테스트벤치
// 랜덤 stall(입력 valid / 출력 ready), 부분 그룹, lane 마스킹,
// 인터리브 모드, 재시작까지 골든 모델과 전수 비교.
//=============================================================================
`timescale 1ns/1ps

module tb_core;
    reg clk = 0, rst_n = 0;
    always #5 clk = ~clk;

    reg start = 0, clear_status = 0;
    reg [31:0] cfg_rows, cfg_cols, cfg_group;
    reg cfg_interleaved = 0;
    reg x_we = 0; reg [8:0] x_addr; reg [31:0] x_wdata; reg [3:0] x_wstrb = 4'hF;
    reg [31:0] s_data; reg [3:0] s_keep = 4'hF; reg s_valid = 0, s_last = 0;
    wire s_ready;
    wire [31:0] m_data; wire [3:0] m_keep; wire m_valid; wire m_last;
    reg m_ready = 0;
    wire busy, done;
    wire [31:0] error_code, cycles, input_words, output_words;

    int8_gemv_core dut (
        .clk(clk), .rst_n(rst_n),
        .start(start), .clear_status(clear_status),
        .cfg_rows(cfg_rows), .cfg_cols(cfg_cols), .cfg_group(cfg_group),
        .cfg_interleaved(cfg_interleaved),
        .x_we(x_we), .x_addr(x_addr), .x_wdata(x_wdata), .x_wstrb(x_wstrb),
        .s_data(s_data), .s_keep(s_keep), .s_valid(s_valid),
        .s_ready(s_ready), .s_last(s_last),
        .m_data(m_data), .m_keep(m_keep), .m_valid(m_valid),
        .m_ready(m_ready), .m_last(m_last),
        .busy(busy), .done(done), .error_code(error_code),
        .cycles(cycles), .input_words(input_words), .output_words(output_words)
    );

    //------------------------------------------------------------ 데이터
    integer R, C, GS, ILV;
    reg signed [7:0] W [0:65535];
    reg signed [7:0] X [0:2047];
    integer exp_cnt, got_cnt, errors;
    reg signed [31:0] expected [0:8191];
    reg got_last;
    reg check_en = 1;   // 실행 도중 reset 시험에서는 버려질 출력이므로 비교하지 않음

    task build_golden;
        integer r, g, j, lim;
        reg signed [31:0] s;
    begin
        exp_cnt = 0;
        for (r = 0; r < R; r = r + 1)
            for (g = 0; g*GS < C; g = g + 1) begin
                s = 0;
                lim = (g*GS + GS < C) ? (g*GS + GS) : C;
                for (j = g*GS; j < lim; j = j + 1)
                    s = s + W[r*C + j] * X[j];
                expected[exp_cnt] = s;
                exp_cnt = exp_cnt + 1;
            end
    end
    endtask

    task load_x;
        integer i, b;
        reg [31:0] wd;
    begin
        for (i = 0; i*4 < C; i = i + 1) begin
            for (b = 0; b < 4; b = b + 1)
                wd[8*b +: 8] = (i*4+b < C) ? X[i*4+b] : 8'h55; // 패딩=쓰레기값
            @(negedge clk);
            x_we = 1; x_addr = i[8:0]; x_wdata = wd;
        end
        @(negedge clk); x_we = 0;
    end
    endtask

    // AXI 규약 준수 송신 (negedge 구동, 수락까지 valid 유지)
    task send_word(input [31:0] d, input last);
        reg accepted;
    begin
        while ($random % 4 == 0) @(negedge clk);     // 랜덤 유휴
        s_data = d; s_last = last; s_valid = 1;
        accepted = 0;
        while (!accepted) begin
            accepted = s_ready;
            @(negedge clk);
        end
        s_valid = 0; s_last = 0;
    end
    endtask

    task stream_all;      // 가중치 (+인터리브 시 스케일 더미) 송신
        integer r, i, g, nw, last_w;
        reg [31:0] wd;
        integer b;
    begin
        nw = (C + 3) / 4;
        @(negedge clk);
        for (r = 0; r < R; r = r + 1) begin
            for (i = 0; i < nw; i = i + 1) begin
                for (b = 0; b < 4; b = b + 1)
                    wd[8*b +: 8] = (i*4+b < C) ? W[r*C + i*4+b] : 8'hAA;
                last_w = (!ILV) && (r == R-1) && (i == nw-1);
                send_word(wd, last_w);
            end
            if (ILV) begin                           // 행당 스케일 더미
                for (g = 0; g*GS < C; g = g + 1)
                    send_word($random,
                              (r == R-1) && ((g+1)*GS >= C));
            end
        end
    end
    endtask

    //------------------------------------------------- 수신 + 비교
    // m_ready는 posedge NBA로 구동: s_ready가 m_ready에 조합 의존하므로
    // negedge 구동 시 TB의 s_ready 샘플과 DUT의 수락 판정이 어긋날 수 있음
    always @(posedge clk) m_ready <= ($random % 3 != 0);
    always @(posedge clk)
        if (m_valid && m_ready && check_en) begin
            if ($signed(m_data) !== expected[got_cnt]) begin
                errors = errors + 1;
                if (errors < 10)
                    $display("  [FAIL] out[%0d]=%0d expected=%0d",
                             got_cnt, $signed(m_data), expected[got_cnt]);
            end
            if (m_last !== (got_cnt == exp_cnt-1)) begin
                errors = errors + 1;
                $display("  [FAIL] m_last mismatch at out[%0d]", got_cnt);
            end
            got_cnt = got_cnt + 1;
        end

    task run_case(input integer rr, cc, gs, ilv);
        integer i, t;
    begin
        R = rr; C = cc; GS = gs; ILV = ilv;
        cfg_interleaved = ilv[0];
        for (i = 0; i < R*C; i = i + 1) W[i] = $random;
        for (i = 0; i < C;   i = i + 1) X[i] = $random;
        build_golden;
        got_cnt = 0;

        load_x;
        @(negedge clk);
        cfg_rows = R; cfg_cols = C; cfg_group = GS;
        start = 1; @(negedge clk); start = 0;

        stream_all;

        t = 0;
        while (!done && t < 400000) begin @(posedge clk); t = t + 1; end
        if (!done) begin
            errors = errors + 1;
            $display("  [FAIL] done 타임아웃 (got=%0d/%0d)", got_cnt, exp_cnt);
        end
        if (got_cnt !== exp_cnt) begin
            errors = errors + 1;
            $display("  [FAIL] 출력 개수 %0d, 기대 %0d", got_cnt, exp_cnt);
        end
        if (error_code !== 32'd0) begin
            errors = errors + 1;
            $display("  [FAIL] error_code=0x%0h", error_code);
        end
        if (input_words !== (R*((C+3)/4) + (ILV ? R*((C+GS-1)/GS) : 0))) begin
            errors = errors + 1;
            $display("  [FAIL] input_words=%0d", input_words);
        end
        $display("  R=%0d C=%0d GS=%0d ilv=%0d : %0d개 출력 OK (cycles=%0d)",
                 R, C, GS, ILV, exp_cnt, cycles);
    end
    endtask

    task bad_cfg(input integer rr, cc, gs);
    begin
        @(negedge clk);
        cfg_rows = rr; cfg_cols = cc; cfg_group = gs; cfg_interleaved = 0;
        start = 1; @(negedge clk); start = 0; @(negedge clk);
        if (busy !== 1'b0 || done !== 1'b1 || error_code !== 32'd1) begin
            errors = errors + 1;
            $display("  [FAIL] ROWS=%0d COLS=%0d GROUP=%0d : busy=%b done=%b error=0x%0h", rr, cc, gs, busy, done, error_code);
        end else
            $display("  ROWS=%0d COLS=%0d GROUP=%0d : busy=0 done=1 error_code=1 OK", rr, cc, gs);
        clear_status = 1; @(negedge clk); clear_status = 0; @(negedge clk);
        if (done !== 1'b0 || error_code !== 32'd0) begin
            errors = errors + 1; $display("  [FAIL] clear_status 후 done=%b error=0x%0h", done, error_code);
        end
    end
    endtask

    task reset_midrun;
        integer i;
    begin
        @(negedge clk); check_en = 0;
        cfg_rows = 20; cfg_cols = 288; cfg_group = 32; cfg_interleaved = 0;
        start = 1; @(negedge clk); start = 0;
        for (i = 0; i < 40; i = i + 1) send_word($random, 1'b0);   // 일부만 보낸 상태
        if (busy !== 1'b1) begin errors = errors + 1; $display("  [FAIL] reset 전 busy=%b", busy); end
        @(negedge clk); rst_n = 0; repeat (3) @(negedge clk);
        if (busy !== 1'b0 || done !== 1'b0 || m_valid !== 1'b0) begin
            errors = errors + 1; $display("  [FAIL] reset 중 busy=%b done=%b m_valid=%b", busy, done, m_valid);
        end else
            $display("  실행 도중 reset : busy=0 done=0 m_valid=0 OK");
        rst_n = 1; repeat (2) @(negedge clk); check_en = 1;
    end
    endtask

    initial begin
        errors = 0;
        repeat (5) @(posedge clk);  rst_n = 1;  repeat (2) @(posedge clk);

        $display("== 1: 800K wq (64x64 GS64) ==");          run_case(64, 64, 64, 0);
        $display("== 2: 800K FFN (10x192 GS64) 재시작 ==");  run_case(10, 192, 64, 0);
        $display("== 3: 15M 치수 (20x288 GS32) ==");         run_case(20, 288, 32, 0);
        $display("== 4: 110M 최대폭 (7x2048 GS64) ==");      run_case(7, 2048, 64, 0);
        $display("== 5: 부분 그룹 (5x100 GS64) ==");          run_case(5, 100, 64, 0);
        $display("== 6: 부분 워드/lane 마스킹 (3x70 GS64) =="); run_case(3, 70, 64, 0);
        $display("== 7: 인터리브 모드 (10x192 GS64) ==");     run_case(10, 192, 64, 1);
        $display("== 8: 인터리브+GS32 (6x288 GS32) ==");      run_case(6, 288, 32, 1);

        $display("== 9: 오류 - 잘못된 설정으로 start ==");
        bad_cfg(0, 64, 64); bad_cfg(32001, 64, 64); bad_cfg(8, 2049, 64); bad_cfg(8, 64, 48);
        $display("== 10: 오류 뒤 정상 실행 (20x288 GS32) =="); run_case(20, 288, 32, 0);
        $display("== 11: reset - 실행 도중 reset ==");        reset_midrun;
        $display("== 12: reset 뒤 정상 실행 (10x192 GS64) =="); run_case(10, 192, 64, 0);

        if (errors == 0) $display("\n*** 전체 PASS ***");
        else             $display("\n*** FAIL: %0d건 ***", errors);
        $finish;
    end

    initial begin #80_000_000; $display("*** TIMEOUT ***"); $finish; end
endmodule
