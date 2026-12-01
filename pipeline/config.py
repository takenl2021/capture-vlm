"""パイプライン全体の設定"""

import re
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent  # capture_vlm/


@dataclass
class Config:
    # --- 処理方式 ---
    mode: str = "section"                        # "section"(節ごと) / "page"(1ページずつ) / "train" / "generate_train_data"。--mode で上書き可

    # --- ディレクトリ ---
    pdf_dir: Path = BASE_DIR / "pdf"
    image_dir: Path = BASE_DIR / "images"
    json_dir: Path = BASE_DIR / "ocr_json"
    output_dir: Path = BASE_DIR / "output_md"
    chunk_dir: Path = BASE_DIR / "chunks"        # 節ごとの区切り(範囲JSON)の保存先

    # --- PDF → 画像(VLM入力専用) ---
    render_dpi: int = 200

    # --- NDLOCR-Lite ---
    ndlocr_dir: Path = BASE_DIR / "ndlocr-lite"  # git submodule として配置したNDLOCR-Lite
    ocr_pdf_dpi: int = 200                       # NDLOCR-LiteがPDFを読み取るときの解像度
    ocr_device: str = "cuda"                     # "cuda" または "cpu"

    # --- VLM ---
    model_id: str = "Qwen/Qwen3-VL-8B-Instruct"            # ここは固定
    max_new_tokens: int = 16384                  # 1ページあたりの最大出力トークン数 規定値は8192
    repetition_penalty: float = 1.0              # 同じ行の繰り返しが起きる場合は 1.05 程度にする
    max_image_pixels: int = 1_600_000            # VLMに渡す画像の最大画素数(A4で約145dpi相当)
    attn_implementation: str = "sdpa"            # メモリ効率の良いattention
    quantization: str | None = None            # "4bit" / "8bit" / None(量子化なし)
    gpu_memory_limit_gib: float = 14.0           # 1枚あたりに載せる上限
    gpu_reserve_gib: float = 2.0                 # 推論時の作業領域として各GPUに残す量
    min_gpu_free_gib: float = 6.0                # 空きがこれ未満のGPUは使わない(小容量GPU・使用中GPUを除外)
    cpu_memory_limit: str = "64GiB"              # GPUに載らない分を置くCPUメモリの上限

    # --- 節ごとの処理(section モード) ---
    section_level: int = 2                       # 区切る見出しの階層(1=章, 2=節)
    max_pages_per_chunk: int = 3                 # 1回にVLMへ入れる最大ページ数(重複ページを含む)
    min_plate_run: int = 2                       # 図版ページがこの枚数以上続けば図版だけでまとめる
    section_max_image_pixels: int = 1_200_000    # 複数ページを入れるため、1枚あたりの画素数を抑える
    table_max_image_pixels: int = 1_600_000      # 表をHTMLにするときの、切り出した表の画像の最大画素数
    boundary_llm: str = "ambiguous"              # 区切り判定でのVLMの使い方: "off" / "ambiguous"(迷う箇所だけ) / "all"
    boundary_use_image: bool = True              # 区切り判定のVLMにページ画像も入力する
    boundary_image_pixels: int = 800_000         # 区切り判定用の画像の最大画素数(見出しの見た目が分かれば十分)
    heading_accept_score: float = 4.0            # 見出しと認める点数
    heading_candidate_score: float = 2.0         # 見出し候補として扱う点数(この間はLLMで確認)
    # 1冊の報告書が複数のPDFに分かれている場合のファイル名の規則(report=報告書名, order=順番)
    report_patterns: tuple = (
        r"^(?P<report>.+)\((?P<order>\d+)\)$",          # eriseki_005(1), eriseki_005(2), ...
        r"^(?P<report>.+?)_(?P<order>\d{3})_\d{3}$",      # 014_001_004, 014_005_008, ...(開始_終了ページ)
    )

    lora_adapter: Path | None = None             # 学習したLoRAを推論に使う場合: experiments/runs/{実行名}/adapter

    # --- 表の切り出し(generate_train_data モード) ---
    table_crop_dir: Path = BASE_DIR / "train_data" / "tables"   # OCRが表と判定した領域の画像の保存先
    table_crop_pad: int = 4                      # 切り出すときに表の周りに足す余白(ページ画像の画素数)

    # --- 学習(train モード: 表の構造認識) ---
    experiment_dir: Path = BASE_DIR / "experiments"                 # 学習・評価の記録の保存先
    own_dataset_dir: Path = BASE_DIR.parent / "make_dataset" / "dataset"  # 自作の学習データ(table_structure.jsonl)
    pubtabnet_dir: Path = BASE_DIR / "train_data" / "pubtabnet"     # PubTabNet を取得・変換して置く場所
    table_structure_prompt: str = "この表の構造を、HTMLで出力してください。"
    own_test_ratio: float = 0.1                  # 自作データのうち評価に回す割合
    own_split_group: str = "page"                # 評価用に分ける単位: "page"(同じページの表はまとめる) / "report" / "table"
    pubtabnet_train_shards: int = 1              # PubTabNet の train から取得するファイル数(1ファイル約1.6万件・約400MB)
    pubtabnet_train_samples: int = 2000          # そこから学習に使う件数
    pubtabnet_test_samples: int = 200            # PubTabNet の val から評価に使う件数
    train_seed: int = 42                         # データの分割・抜き出し・LoRAの初期値・学習順の乱数の種
    # 実験の指定(--run / --init / --train-data / --eval-data / --models で上書き)
    train_run: str | None = None                 # 学習の実行名(省略時は日時・データ・初期値から自動で付ける)
    train_init: str = "base"                     # 重みの初期値: "base"(学習前のモデル) / 学習済みの実行名(続きから学習)
    train_datasets: tuple = ("pubtabnet", "own")
    eval_datasets: tuple = ("own",)
    eval_models: tuple = ()                      # 評価するモデル("base" / 実行名)。空なら今回の実行のみ
    eval_base: bool = False                      # True のとき base も評価する(--evaluate-base で有効化)
    # LoRA・学習のハイパーパラメータ
    lora_r: int = 16
    lora_alpha: int = 4                          # 過学習を考慮して32->4に変更(2026/12/1)
    lora_dropout: float = 0.05
    lora_target_modules: tuple = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
                                  "in_proj_qkv", "in_proj_z", "out_proj")  # 言語モデル側の線形層(画像エンコーダは対象外)
    train_epochs: int = 3                        # 2->3(2026/11/27)
    learning_rate: float = 5e-5                  # 1e-4->5e-5に学習率を遅くした(2026/11/27)
    warmup_ratio: float = 0                      # ウォームアップを0.03->0に変更(2026/12/1)
    grad_accum_steps: int = 4                    # 1表ずつ処理し、この件数ごとに重みを更新する 8->4(2026/11/27)
    max_grad_norm: float = 1.0
    fp16_loss_scale: float = 1.0                 # fp16(Pascal・Volta)での損失の倍率。大きくすると線形注意の層の勾配が溢れる
    train_max_image_pixels: int = 1_000_000      # 学習・評価で表の画像に使う最大画素数
    train_max_length: int = 6144                 # これより長い(画像+正解のトークン数)表は学習に使わない
    train_gpu_reserve_gib: float = 6.0           # 学習時に各GPUに残す作業領域(推論時より多く要る)
    train_log_steps: int = 4                     # 何回の更新ごとに損失を表示するか
    eval_max_new_tokens: int = 4096              # 評価での最大出力トークン数(自作データの最長の表で約3600)

    # --- 共通 ---
    overwrite: bool = False

    # ページ画像のファイル名: {PDF名}_p0001
    page_name_re: re.Pattern = field(default=re.compile(r"^(?P<doc>.+)_p(?P<page>\d{4})$"))

    @property
    def ndlocr_script(self) -> Path:
        return self.ndlocr_dir / "src" / "ocr.py"

    @property
    def page_md_dir(self) -> Path:
        return self.output_dir / "pages"

    @staticmethod
    def page_stem(doc_name: str, page_no: int) -> str:
        return f"{doc_name}_p{page_no:04d}"