臺灣工程民事判決結果分類：資料擷取錯誤與文本結果洩漏對預測力之影響
資料與程式重現資料包（v8：依口試委員意見修訂）
國立臺北科技大學 碩士論文　研究生：莊昇千

零、資料取得說明

  本公開 repo 不含原始與判定資料，以下內容存放於另一個私人 repo：
    01_原始與判定資料（8 個 .csv，即 02、03 資料夾內 .csv 之來源）
    04_資料判定程式
    06_複核表
  如需使用請email:superwilly1122@gmail.com，核准後將加為 collaborator。
  取得後，將私人 repo 中之 01_原始與判定資料、04_資料判定程式、06_複核表 三個資料夾複製到本專案根目錄
  （02 之部分程式以 ../06_複核表/ 相對路徑讀取複核表），再將 8 個 .csv 複製一份到 02_傳統機器學習 與
  03_深度學習（程式以相對路徑讀取各自資料夾內之 .csv）：
    PowerShell：Copy-Item 01_原始與判定資料\*.csv 02_傳統機器學習\; Copy-Item 01_原始與判定資料\*.csv 03_深度學習\
    bash      ：cp 01_原始與判定資料/*.csv 02_傳統機器學習/ && cp 01_原始與判定資料/*.csv 03_深度學習/

一、資料夾內容

01_原始與判定資料（不公開，取得方式見「零、資料取得說明」）
  engineering_judgments_300_v3_refetched2.csv  司法院裁判書系統檢索之 300 筆原始資料（爬蟲擷取欄位）
  verified_labels.csv            判決結果標籤，依主文逐筆判定，附判定依據與主文摘錄
  party_types_verified.csv       F8 當事人類型，依判決書抬頭逐筆判定原告與被告身分
  case_features_verified.csv     F2 請求類型、F3 爭議原因、F4 工程類型之逐筆判定（v6：F2／F4 已套用作者裁決結果，
                                 見「作者裁決紀錄」欄）
  non_engineering_exclusions.csv 非民事工程案件排除清單（55 筆，附排除理由）
  step1_audit_inclusions.csv     v6：步驟 1 排除之 50 筆經全文稽核後補回之 2 筆
  claim_amounts_verified.csv     v6：F6 依據之原告起訴請求金額（90 筆，依判決全文逐筆核對）
  text_plaintiff_claims.csv      v6：判決全文之「原告主張」段落（文本遮蔽實驗用）
  case_features_verified.csv     v6：F3 改依原告主張判定（「爭議類型」）；舊定義保留於「爭議類型_法院爭點」

02_傳統機器學習（論文第四章主線 A，表 4.1–4.6、圖 4.1–4.4）
  run_local_analysis.py  決策樹、隨機森林、類神經網路、支援向量機之巢狀交叉驗證、
                         置換檢定、特徵重要性與資料版本比較
  sample_filters.py      樣本逐步篩選（300 → 252 → 189 → 134 → 95 → 90）
  build_features.py      F1–F8 編碼（嚴格訴前特徵集 18 維；全部特徵 20 維）
  text_mask.py           v6：主文與結論句遮蔽
  執行前需將 01 資料夾之 .csv 複製到本資料夾（見「零、資料取得說明」）

03_深度學習（論文第四章主線 B，表 4.7–4.14、圖 4.5–4.7）
  run_experiment.py        文本卷積網路、雙向長短期記憶網路、轉換器編碼器、融合模型
  train_eval.py            重複分層五折訓練與評估
  significance_repeated.py McNemar 檢定（Holm 校正）、拔靴法信賴區間、機率校準
  run_ablation.py          v6：文本遮蔽（原始／遮蔽結論句／原告主張）× 融合策略（純文本、早期融合、
                           晚期融合、純結構化 MLP、純結構化隨機森林）
  data/text_mask.py        v6：主文與結論句遮蔽
  models/text_encoders.py  三種文本編碼器（文本卷積網路、雙向長短期記憶網路、轉換器編碼器）
  models/fusion_model.py   融合模型
  data/text_processing.py  字元級文本前處理（Vocabulary、encode_texts）
  data/synthetic_data.py   資料載入（load_real_dataset）
  執行前需將 01 資料夾之 .csv 複製到本資料夾（見「零、資料取得說明」）

04_資料判定程式（不公開，取得方式見「零、資料取得說明」）
  relabel_by_zhuwen.py     產生 verified_labels.csv（依主文判定標籤）
  fix_party_types.py       產生 party_types_verified.csv
  verify_case_features.py  產生 case_features_verified.csv
  以上程式為逐筆判定結果之紀錄，重現分析時不需重新執行。

05_結果檔（論文第三至五章所有數值之來源）
  local_results_v6.json      傳統機器學習、2×2 實驗、單項修正、基準線之正式結果（作者本機 Windows 執行）
  results_v6_s5_merits_pre_filing_raw_full_protocol_*.json  深度學習結果（嚴格訴前特徵集，Colab）
  results_v6_s5_merits_all_raw_full_protocol_*.json         深度學習結果（全部特徵，敏感度分析，Colab）
  ablation_v6_*.json         文本遮蔽 × 融合策略消融實驗結果（Colab）
  compute_thesis_numbers.py  由上述四個檔案計算論文所列點估計、95% 信賴區間、配對置換檢定（Holm 校正）、
                             混淆矩陣與機率校準；執行：cd 05_結果檔
                             python compute_thesis_numbers.py local_results_v6.json . thesis_numbers.pkl

06_複核表（不公開，取得方式見「零、資料取得說明」）
  非民事工程案件複核表.xlsx、99筆判決標籤稽核表.xlsx
  步驟1排除50筆_篩選稽核表_全文確認版.xlsx   v6：步驟 1 排除案件之全文稽核（補回 2 筆之理由）
  標註一致性分析_Kappa.xlsx                 v6：兩份大型語言模型輔助標註之一致性（Cohen's Kappa）
  LLM輔助標註_不一致案件_作者裁決表_29筆.xlsx  v6：不一致案件之作者逐筆裁決與理由
  F3爭議原因_依原告主張重新編碼_90筆.xlsx      v6：F3 新定義之逐筆判定
  F6案件規模_起訴請求金額校正表_88筆.xlsx      v6：F6 起訴請求金額之逐筆核對

07_圖表程式
  make_figures.py  繪製圖 3.1 與圖 4.1–4.7；數值來自 05_結果檔 之 thesis_numbers.pkl，於本資料夾輸出 PNG
  執行：cd 07_圖表程式　python make_figures.py ../05_結果檔/thesis_numbers.pkl ./
       （需 matplotlib 與 Noto Sans CJK TC 字型）

二、執行環境（同論文表 3.8）

  傳統機器學習：Windows、Python 3.11.9、scikit-learn 1.9.0、numpy 2.1.3、pandas 2.2.3
  深度學習：Google Colab、Python 3.13、PyTorch 2.11.0+cu128、NVIDIA T4

三、重現步驟

1. 傳統機器學習（約 40 分鐘）
     cd 02_傳統機器學習
     python run_local_analysis.py --quick   （快速檢查，確認可執行）
     python run_local_analysis.py           （正式版，輸出 local_results_v6.json）

2. 深度學習（Colab，GPU，約 30 分鐘）
     cd 03_深度學習
     python run_experiment.py --mode full_protocol --data real --csv-path engineering_judgments_300_v3_refetched2.csv --seeds 42 43 44 --n-repeats 2
     python run_experiment.py --mode full_protocol --data real --csv-path engineering_judgments_300_v3_refetched2.csv --seeds 42 43 44 --n-repeats 2 --feature-set all
     python run_ablation.py --csv-path engineering_judgments_300_v3_refetched2.csv
   第一行為嚴格訴前特徵集，第二行為全部特徵（敏感度分析），第三行為遮蔽與消融實驗。
   產出之 JSON 放入 05_結果檔 後，以 compute_thesis_numbers.py 彙整論文數值。
   （significance_repeated.py 為 v5 之 McNemar 檢定程式，保留供參考；v6 論文之模型比較改用
     compute_thesis_numbers.py 之配對置換檢定。）

3. 執行時應看到樣本篩選結果為 90 筆，類別分布（敗訴／部分勝訴／全勝）＝ 25／39／26。

四、說明

  交叉驗證為重複分層五折、重複 2 次（共 10 次評估）；隨機種子固定。
  傳統機器學習部分，作者於 Windows 本機與 Linux 環境各執行一次，兩份 local_results_v6.json 之全部
  預測與指標完全相同（執行時間與環境資訊除外）。深度學習部分於 Colab GPU 重複執行，純文本模型之
  預測亦相同；若套件或硬體版本不同，GPU 浮點運算差異仍可能使數值在小數第三位略有出入。

五、v8 口試後新增內容（論文第 3.1、3.5、3.7、3.8、4.10 節）

  02_傳統機器學習
    run_revision_analysis.py   補充分析：等長遮蔽對照、TF-IDF 關鍵字與雜訊、擷取錯誤之關聯、
                               2×2 實驗之效果量、檢定力與學習曲線、兩個語言模型與定稿資料之比較、
                               依裁判日期之時間切分與跨期間驗證（表 4.15–4.22、4.25，圖 4.8）
                               執行：cd 02_傳統機器學習　python run_revision_analysis.py
                               輸出：revision_results_v8.json（約 5 分鐘）
                               執行前需先取得 06_複核表（見「零、資料取得說明」）
    revision_results_v8.json   上述程式之結果（請於本機重跑後以新檔取代）
    colab_embedding_compare.py 繁體中文斷詞（字元片段／jieba／CKIP）與預訓練嵌入
                               （ckiplab/bert-base-chinese、bert-base-chinese、chinese-roberta-wwm-ext、
                               bert-base-multilingual-cased、bert-base-uncased）之比較（表 4.24）
                               於 Colab 執行（建議 GPU）：
                                 !pip install -q transformers jieba ckip-transformers
                                 %cd 02_傳統機器學習
                                 !python colab_embedding_compare.py
                               輸出：embedding_compare_results.json
                               （作者於 115/11/09 執行之正式結果已放在 05_結果檔）
    colab_lawformer_compare.py 預訓練法律語言模型 Lawformer（繁體輸入、OpenCC 轉簡體輸入）之比較（表 4.24 末兩列）
                               Colab：!pip install -q opencc-python-reimplemented
                                      !python colab_lawformer_compare.py
                               輸出：lawformer_results.json（作者於 115/11/09 以 T4 GPU 執行之結果已放在 05_結果檔）

  03_深度學習
    model_summary.py           以 torchinfo 輸出融合模型各層維度與參數量（圖 3.6）
                               執行：pip install torchinfo　python model_summary.py
    model_summary.txt／.json   輸出結果（全模型 281,818 個參數；字元詞彙表 1,781 字）

  06_複核表（不公開，取得方式見「零、資料取得說明」）
    第二位標註者_盲測標註表_88筆_ChatGPT回傳.xlsx  ChatGPT 盲標回傳檔；「標註說明」與「判定規則」
                                                  兩個工作表即為當時之提示內容（論文表 3.7）
    法律專家盲審_標註表_30筆.xlsx                  寄給法律專家之盲測表（不含答案）
    專家盲審_一致性計算.py                         專家回傳後計算一致率與 Cohen's Kappa（表 4.23）；
                                                  對照表由研究者另行保存，不放入本資料包

  07_圖表程式
    figs_v8_flow.py     圖 3.2–3.6（子系統流程圖與融合模型架構圖）
                        執行：python figs_v8_flow.py ./
    figs_v8_results.py  圖 4.8（學習曲線）
                        執行：python figs_v8_results.py ../02_傳統機器學習/revision_results_v8.json ./

六、法律專家盲測結果（論文第 4.10.6 節、表 4.23；115/11/16 回收）

  06_複核表（不公開，取得方式見「零、資料取得說明」）
    法律專家盲審_標註表_30筆_專家回傳.xlsx   執業律師之盲測回傳檔（30 筆）
    專家盲審_一致性結果.xlsx                  一致率、Kappa 與不一致明細（由下列程式產生）
  02_傳統機器學習
    run_expert_analysis.py   專家與定稿資料、Claude、ChatGPT、爬蟲擷取值之一致率與 Cohen's Kappa；
                             並依盲測發現之 2 筆錯誤（114年度簡上字第81號標籤、114年度上字第429號反訴處理）
                             更正後重跑主線 A 與 TF-IDF，作為敏感度分析
                             執行：cd 02_傳統機器學習　python run_expert_analysis.py（約 10 分鐘）
                             執行前需先取得 06_複核表（見「零、資料取得說明」）
    expert_results.json      上述程式之結果
  07_圖表程式
    figs_v8_flow.py          圖 3.3 已更新為含專家盲測結果之版本
    apply_expert_corrections.py  將 2 筆更正套用到某資料夾內的判定檔複本（敏感度分析用，勿對原始檔執行）
                             深度學習敏感度分析（Colab，T4 GPU，約 20–30 分鐘）：
                               !cp -r 03_深度學習 03_深度學習_專家更正
                               !python 02_傳統機器學習/apply_expert_corrections.py 03_深度學習_專家更正
                               %cd 03_深度學習_專家更正
                               !python run_ablation.py --csv-path engineering_judgments_300_v3_refetched2.csv
                             結果：05_結果檔/ablation_v6_專家更正_20261118_022541.json（深度學習，Colab T4）
                                   05_結果檔/2x2_專家更正.json（2×2 實驗，隨機森林）
