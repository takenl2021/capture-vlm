"""generate_train_data モード: OCRが表(表組)と判定した領域を切り出し、VLMでHTMLにして学習データ用に保存する

[crop] 出力(Config.table_crop_dir、初期値は train_data/tables/):
  {PDF名}_p0001_t01.png   切り出した表の画像(ページ内で上から順に t01, t02, ...)
  {PDF名}_p0001_t01.json  元のPDF・ページ・OCR座標での位置・確信度・画像上の切り出し範囲
[vlm] 出力:
  {PDF名}_p0001_t01.html  切り出した画像と表の中のOCRの行からVLMに作らせた表(section モードの表と同じ形式)
"""

import json
from pathlib import Path

from PIL import Image

from .base import Step
from .section.figures import FIGURE_CAPTION_RE, FigureRegistry, Table
from .section.ocr_page import TABLE_BLOCK_TYPES, Block, OcrPage, _box
from .section.prompts import build_table_prompt
from .section.table_html import build_table_html


class TableCropper(Step):
    name = "表の切り出し(学習データ用)"

    def run(self) -> None:
        out_dir = self.config.table_crop_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        json_paths = sorted(p for p in self.config.json_dir.glob("*.json") if self.targets.includes(p.stem))
        if not json_paths:
            self.log(f"OCR結果がありません: {self.config.json_dir}(--only ocr を先に実行してください)")
            return
        n_tables = n_saved = n_missing = 0
        for json_path in json_paths:
            data = json.loads(json_path.read_text(encoding="utf-8"))
            tables = [b for b in data.get("blocks", []) if b.get("type") in TABLE_BLOCK_TYPES]
            if not tables:
                continue
            n_tables += len(tables)
            img_path = self.config.image_dir / f"{json_path.stem}.png"
            if not img_path.exists():
                self.log(f"[警告] ページ画像がありません: {img_path.name}(--only pdf を先に実行してください)")
                n_missing += len(tables)
                continue
            n_saved += self._crop_page(json_path.stem, data, tables, img_path)
        msg = f"{len(json_paths)}ページ中、表 {n_tables}個 / 新たに保存 {n_saved}個"
        if n_missing:
            msg += f" / 画像が無く保存できなかった表 {n_missing}個"
        self.log(f"{msg} → {out_dir}")

    def _crop_page(self, stem: str, data: dict, tables: list[dict], img_path) -> int:
        """1ページ分の表を切り出す(OCRとページ画像で解像度が違うため座標を換算する)"""
        tables = sorted(tables, key=lambda b: (_box(b["boundingBox"])[1], _box(b["boundingBox"])[0]))
        size = data.get("page") or {}
        info = data.get("imginfo") or {}
        img = None
        saved = 0
        for i, block in enumerate(tables, 1):
            name = f"{stem}_t{i:02d}"
            out = self.config.table_crop_dir / f"{name}.png"
            if out.exists() and not self.config.overwrite:
                continue
            if img is None:
                img = Image.open(img_path).convert("RGB")
            ocr_w = int(size.get("width") or info.get("img_width") or img.width)
            ocr_h = int(size.get("height") or info.get("img_height") or img.height)
            sx, sy = img.width / ocr_w, img.height / ocr_h
            x0, y0, x1, y1 = _box(block["boundingBox"])
            pad = self.config.table_crop_pad
            box = (max(0, int(x0 * sx) - pad), max(0, int(y0 * sy) - pad),
                   min(img.width, int(x1 * sx) + pad), min(img.height, int(y1 * sy) + pad))
            if box[2] <= box[0] or box[3] <= box[1]:
                self.log(f"[警告] {name}: 領域の大きさが0のため飛ばします")
                continue
            img.crop(box).save(out)
            m = self.config.page_name_re.match(stem)
            meta = {
                "id": name,
                "image": out.name,
                "pdf": f"{m['doc']}.pdf" if m else None,
                "page": int(m["page"]) if m else None,
                "page_image": img_path.name,
                "type": block.get("type"),
                "confidence": block.get("confidence"),
                "boundingBox": block["boundingBox"],          # OCRの座標
                "ocr_page_size": [ocr_w, ocr_h],
                "crop_box": list(box),                        # ページ画像上の切り出し範囲(x0, y0, x1, y1)
                "page_image_size": [img.width, img.height],
            }
            out.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            saved += 1
        return saved


class TableHtmlConverter(Step):
    """[vlm] 切り出した表を1つずつ、画像と表の中のOCRの行からVLMでHTMLにする"""

    name = "VLM → 表のHTML(学習データ用)"

    def run(self) -> None:
        metas = [p for p in sorted(self.config.table_crop_dir.glob("*.json"))
                 if self.targets.includes(p.stem.rsplit("_t", 1)[0])]
        if not metas:
            self.log(f"切り出した表がありません: {self.config.table_crop_dir}(--only crop を先に実行してください)")
            return
        tasks = [p for p in metas if self.config.overwrite or not p.with_suffix(".html").exists()]
        if not tasks:
            self.log(f"表 {len(metas)}個はすべてHTML化済みです")
            return

        from .vlm_converter import get_client  # torch の読み込みは必要になってから
        client = get_client(self.config)
        self.log(f"{len(tasks)}個の表をHTMLにします(HTML化済み {len(metas) - len(tasks)}個はスキップ)")
        n_error = 0
        for i, meta_path in enumerate(tasks, 1):
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.log(f"[{i}/{len(tasks)}] {meta['id']}")
            try:
                table, page = self._load(meta)
                self.log(f"  キャプション: {table['caption'] or '(なし)'} / 表の中のOCRの行 {len(table['line_ids'])}行")
                result = client.generate(meta_path.with_name(meta["image"]), build_table_prompt(table, page["ocr"]),
                                         max_pixels=self.config.table_max_image_pixels)
                self.log(f"  出力 {result.num_tokens} トークン")
                html, ok = build_table_html(table, page["pdf"], page, result.text)
                if not ok:
                    self.log("  [警告] 出力を表として読めませんでした(HTMLの <pre class='raw'> に出力をそのまま残します)")
                if result.truncated:
                    self.log("  [警告] 出力が上限に達して途中で打ち切られました")
                    html += "<!-- warning: output truncated -->\n"
                meta_path.with_suffix(".html").write_text(html, encoding="utf-8")
            except Exception as e:
                n_error += 1
                self.log(f"  [エラー] {e}")
        if n_error:
            self.log(f"[警告] {n_error}個の表でエラーが起きました(もう一度実行すると、その表だけやり直します)")

    def _load(self, meta: dict) -> tuple[dict, dict]:
        """build_table_prompt・build_table_html に渡す、表とページの情報(section モードの chunk JSON と同じ形)を作る"""
        ocr_path = self.config.json_dir / f"{Path(meta['page_image']).stem}.json"
        data = json.loads(ocr_path.read_text(encoding="utf-8"))
        page = OcrPage(None, data)  # 報告書の中での位置(ref)は使わない
        x0, y0, x1, y1 = _box(meta["boundingBox"])
        block = Block(meta["type"], x0, y0, x1, y1, float(meta.get("confidence") or 0))
        inner = Table(meta["id"], page, block, "").inner_lines()
        table = {"id": meta["id"], "page": meta["page"], "boundingBox": meta["boundingBox"],
                 "confidence": meta.get("confidence"), "image": meta["image"],
                 "caption": FigureRegistry._caption(page, block, FIGURE_CAPTION_RE),
                 "line_ids": [l.id for l in inner]}
        page_info = {"pdf": meta["pdf"].removesuffix(".pdf") if meta.get("pdf") else meta["id"],
                     "page_no": meta["page"], "printed_page": page.folio, "ocr": data}
        return table, page_info
