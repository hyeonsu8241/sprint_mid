import os
import json
import csv
import logging
import unicodedata
from pathlib import Path
from typing import Any, Dict, List

import pdfplumber
from paddleocr import PaddleOCR
from hwp_hwpx_parser import Reader
from func_timeout import func_timeout, FunctionTimedOut

from src.parsing.data_loader import load_documents
from src.parsing.meta_db import load_metadata_db
from src.parsing.parser import (
    create_chunks,
    convert_chunks_to_rag_format,
)

# 로거 설정
logger = logging.getLogger(__name__)

class SimpleDocument:
    def __init__(self, page_content, metadata):
        self.page_content = page_content
        self.metadata = metadata

def hybrid_parsing(
    data_dir="data", 
    csv_path="data/data_list.csv", 
    match_threshold=0.55, 
    chunk_mode="semantic", 
    chunk_size=500, 
    chunk_overlap=50, 
    semantic_threshold=80, 
    sem_rec_chunksize=1200, 
    sem_rec_overlap=100, 
    sentences_per_chunk=3, 
    sentence_overlap=1,
    embed_provider="local",
    use_contextual=False
):
    ocr_engine = PaddleOCR(use_angle_cls=True, lang='korean', device='gpu')

    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"data 폴더가 없습니다: {data_dir}")

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV 파일이 없습니다: {csv_path}")

    # 1. 기존 메타데이터 DB 로드 (하위 호환성 유지)
    metadata_map, _ = load_metadata_db(
        csv_path=Path(csv_path),
        data_dir=Path(data_dir),
        threshold=match_threshold,
    )

    documents = []
    print(f"[Hybrid Parser] Scanning PDF and HWP files in '{data_dir}' directory...")

    # ======= 문서 파일 스캔 및 텍스트 추출 =======
    for file_name in os.listdir(data_dir):
        file_path = os.path.join(data_dir, file_name)
        ext = os.path.splitext(file_name)[1].lower()

        if ext in [".csv", ".json"] or file_name.startswith("~"):
            continue

        # --- TRACK A: PDF 처리 (pdfplumber 활용 및 표 구조 보존) ---
        if ext == ".pdf":
            try:
                with pdfplumber.open(file_path) as pdf:
                    for page_num, page in enumerate(pdf.pages, start=1):
                        text = page.extract_text() or ""
                        tables = page.extract_tables()

                        table_text = ""
                        if tables:
                            for table in tables:
                                for row in table:
                                    table_text += " | ".join([str(cell).strip() if cell else "" for cell in row]) + "\n"

                        ocr_text = ""
                        if len(text.strip()) < 50:
                            try:
                                ocr_result = ocr_engine.ocr(file_path)
                                if ocr_result and ocr_result[0]:
                                    ocr_text = "\n".join([line[1][0] for line in ocr_result[0]])
                            except Exception as ocr_err:
                                print(f"[Warning] PaddleOCR Error 발생: {ocr_err}")

                        full_content = f"{text}\n\n[OCR Extracted Data]\n{ocr_text}\n\n[Table Data]\n{table_text}"

                        documents.append(SimpleDocument(
                            page_content=full_content,
                            metadata={"source": file_path, "page": page_num}
                        ))
            except Exception as e:
                print(f"[Error] Failed to parse PDF ({file_name}): {e}")

        # --- TRACK B: HWP 처리 (타임아웃 및 안전 추출 적용) ---
        elif ext in [".hwp", ".hwpx"]:
            def _parse_hwp_safely(fp):
                with Reader(fp) as r:
                    hwp_text = r.text or ""
                    hwp_tables = r.tables or []
                    table_str = ""
                    if hwp_tables:
                        for table in hwp_tables:
                            table_str += f"\n[Table Data]\n{str(table)}\n"
                    return f"{hwp_text}\n\n{table_str}"

            try:
                full_content = func_timeout(30, _parse_hwp_safely, args=[file_path])

                documents.append(SimpleDocument(
                    page_content=full_content,
                    metadata={
                        "source": file_path,
                        "file_name": file_name,
                        "page": 1
                    }
                ))
                print(f"[Success] Parsed HWP: {file_name}")

            except FunctionTimedOut:
                print(f"[TimeOut] {file_name} parsing exceeded 30 seconds. Skipping file.")
                continue
            except Exception as e:
                print(f"[Error] Failed to parse HWP ({file_name}): {e}")

    print(f"[Info] Extracted {len(documents)} pages/texts. Proceeding to chunking stage.")

    # 3. 문서 청킹 처리 (Hydra 유기적 변수 동기화)
    chunks = create_chunks(
        documents=documents,
        chunk_mode=chunk_mode,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        semantic_threshold=semantic_threshold,
        sem_rec_chunksize=sem_rec_chunksize,
        sem_rec_overlap=sem_rec_overlap,
        sentences_per_chunk=sentences_per_chunk,
        sentence_overlap=sentence_overlap,
        embed_provider=embed_provider,
        use_contextual=use_contextual
    )

    rag_data = convert_chunks_to_rag_format(chunks, metadata_map=metadata_map)
    print("[Info] Starting metadata correction process...")

    # 4. CSV 원본 파일 직접 로드
    raw_csv_rows = []
    try:
        with open(csv_path, "r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                raw_csv_rows.append(row)
    except Exception as csv_err:
        print(f"[Warning] Failed to load CSV with utf-8-sig ({csv_err}). Retrying with 'euc-kr'...")
        with open(csv_path, "r", encoding="euc-kr") as f:
            reader = csv.DictReader(f)
            for row in reader:
                raw_csv_rows.append(row)

    # 5. CSV 헤더명을 동적으로 탐색 및 매핑
    file_col, budget_col, org_col, date_col = None, None, None, None
    start_date_col, end_date_col = None, None

    if raw_csv_rows:
        headers = list(raw_csv_rows[0].keys())
        clean_headers = [str(h).strip().replace(" ", "") for h in headers]
        print(f"[Debug] Detected raw CSV headers from file: {headers}")
        
        for h, ch in zip(headers, clean_headers):
            if ch in ['파일명', 'file_name', 'filename']: file_col = h; break
        if not file_col:
            for h, ch in zip(headers, clean_headers):
                if '파일' in ch or 'file' in ch: file_col = h; break

        for h, ch in zip(headers, clean_headers):
            if ch in ['사업금액', '사업비', '예산', 'budget', 'budget_amt', '금액']: budget_col = h; break
        if not budget_col:
            for h, ch in zip(headers, clean_headers):
                if '금액' in ch or '예산' in ch or '비' in h or 'budget' in ch: budget_col = h; break

        for h, ch in zip(headers, clean_headers):
            if ch in ['발주기관', '주관기관', '수요기관', 'organization', 'org']: org_col = h; break
        if not org_col:
            for h, ch in zip(headers, clean_headers):
                if '기관' in ch or 'org' in ch: org_col = h; break

        for h, ch in zip(headers, clean_headers):
            if '공개' in ch or '공고' in ch or 'date' in ch or '등록' in ch: date_col = h; break
        for h, ch in zip(headers, clean_headers):
            if '시작' in ch or 'start' in ch: start_date_col = h; break
        for h, ch in zip(headers, clean_headers):
            if '마감' in ch or 'deadline' in ch or '종료' in ch: end_date_col = h; break
                
        print(f"[Debug] Dynamic mapping results -> File: [{file_col}], Budget: [{budget_col}], Org: [{org_col}]")

    def clean_text(text):
        if not text:
            return ""
        normalized = unicodedata.normalize('NFC', str(text)).lower()
        for ext_to_del in ['.pdf', '.hwp', '.hwpx', '.docx', '.xlsx', '.csv']:
            normalized = normalized.replace(ext_to_del, "")
        return normalized.replace("_", "").replace(" ", "").replace("…", "").strip()

    # 6. 메타데이터 정밀 매칭 보정
    match_success_count = 0
    debug_count = 0
    
    for chunk in rag_data:
        is_nested = "metadata" in chunk and isinstance(chunk["metadata"], dict)
        target_dict = chunk["metadata"] if is_nested else chunk

        chunk_file = target_dict.get("file_name", "") or target_dict.get("title", "") or target_dict.get("doc_id", "") or chunk.get("id", "")
        clean_chunk_key = clean_text(chunk_file)

        matched_meta = None
        if clean_chunk_key:
            for row in raw_csv_rows:
                csv_file_name = row.get(file_col, "") if file_col else ""
                clean_csv_key = clean_text(csv_file_name)

                if clean_csv_key:
                    if clean_csv_key in clean_chunk_key or clean_chunk_key in clean_csv_key:
                        matched_meta = row
                        match_success_count += 1
                        if debug_count < 3:
                            print(f"[Match Success] Chunk Keyword [{clean_chunk_key}] <-> CSV Filename [{clean_csv_key}]")
                            debug_count += 1
                        break

        # 7. 실제 복구된 데이터 내부 계층에 int 정수형으로 변환 적용
        if matched_meta:
            real_budget = matched_meta.get(budget_col, "0") if budget_col else "0"
            try:
                real_budget = str(real_budget).replace(",", "").replace("원", "").replace(" ", "").strip()
                target_dict["budget"] = int(float(real_budget)) if real_budget else 0
            except:
                target_dict["budget"] = 0

            if date_col: target_dict["announcement_date"] = matched_meta.get(date_col, "")
            if start_date_col: target_dict["bid_start"] = matched_meta.get(start_date_col, "")
            if end_date_col: target_dict["bid_deadline"] = matched_meta.get(end_date_col, "")
            if org_col: target_dict["organization"] = matched_meta.get(org_col, target_dict.get("organization", "기타 기관"))
            
            target_dict["title"] = unicodedata.normalize('NFC', str(chunk_file))
            target_dict["file_name"] = unicodedata.normalize('NFC', str(chunk_file))

            fn_lower = str(target_dict.get("file_name", "")).lower()
            if ".hwp" in fn_lower or ".hwpx" in fn_lower:
                target_dict["file_type"] = "hwp"
            elif ".pdf" in fn_lower:
                target_dict["file_type"] = "pdf"

    print(f"[Info] Successfully matched {match_success_count} chunks out of {len(rag_data)} with CSV records.")

    # 8. 최종 보정 완료된 데이터를 캐시 파일로 저장
    cache_path = os.path.join(data_dir, "parsed_cache_hybrid.json")
    try:
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(rag_data, f, ensure_ascii=False, indent=4)
        print(f"[Cache Complete] Successfully saved corrected RAG data to '{cache_path}'")
    except Exception as cache_err:
        print(f"[Error] Failed to write cache file: {cache_err}")

    print(f"[Info] Parsing completed. Total {len(rag_data)} chunks generated.")
    return rag_data


def run_parsing(
    chunk_mode: str = "semantic",
    use_contextual: bool = False,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    semantic_threshold: int = 80,
    sem_rec_chunksize: int = 1200,
    sem_rec_overlap: int = 100,
    sentences_per_chunk: int = 3,
    sentence_overlap: int = 1,
    match_threshold: float = 0.55,
    embed_provider: str = "local",
    data_dir: str = "data",
    csv_path: str = "data/data_list.csv"
) -> List[Dict[str, Any]]:
    """
    [Hybrid + PaddleOCR] 오토 파이프라인 허브 역할 수행
    """
    data_path = Path(data_dir)
    csv_file = Path(csv_path)

    if not data_path.is_dir():
        logger.error(f"데이터 폴더가 없습니다. 경로: {data_path.resolve()}")
        raise FileNotFoundError(f"data 폴더를 찾을 수 없습니다: {data_path}")

    if not csv_file.is_file():
        logger.error(f"메타데이터 CSV 파일이 없습니다. 경로: {csv_file.resolve()}")
        raise FileNotFoundError(f"CSV 파일을 찾을 수 없습니다: {csv_file}")

    logger.info("--- 파싱 파이프라인 시작 (Hybrid + PaddleOCR 연동형) ---")

    try:
        rag_data = hybrid_parsing(
            data_dir=data_dir,
            csv_path=csv_path,
            match_threshold=match_threshold,
            chunk_mode=chunk_mode,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            semantic_threshold=semantic_threshold,
            sem_rec_chunksize=sem_rec_chunksize,
            sem_rec_overlap=sem_rec_overlap,
            sentences_per_chunk=sentences_per_chunk,
            sentence_overlap=sentence_overlap,
            embed_provider=embed_provider,
            use_contextual=use_contextual
        )
    except Exception as e:
        logger.error(f"하이브리드 파싱 엔진 구동 중 오류 발생: {e}", exc_info=True)
        raise

    logger.info(f"파싱 파이프라인 최종 완료: 총 {len(rag_data)}개 청크 배달 완료.")
    return rag_data