"""本地网页服务：127.0.0.1 上的单页应用后端。

只依赖 Python 标准库（http.server），不引入 Flask/FastAPI：
端侧产品不该为了界面多背一套运行时依赖，也方便演示时"双击就能跑"。

启动：
  E:\\Python312\\python.exe web_server.py
  E:\\Python312\\python.exe web_server.py --port 8080
然后浏览器打开 http://127.0.0.1:8000

接口一览：
  GET  /                       单页界面
  GET  /api/health             服务与模型状态
  GET  /api/terms              术语库
  POST /api/terms              新增/更新术语
  POST /api/terms/delete       删除术语
  GET  /api/terms/export       导出 CSV
  POST /api/terms/candidates   从论文里挖候选术语
  POST /api/upload?name=x.pdf  上传 PDF（原始字节）
  POST /api/run                启动处理任务，返回 task_id
  GET  /api/task/<id>          查询任务进度与结果
  GET  /api/notes              历史笔记
  GET  /api/note/<id>          单条笔记
"""

import base64
import io
import argparse
import hashlib
import json
import mimetypes
import os
import re
import shutil
import socket
import subprocess
import threading
import time
import traceback
import uuid
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from urllib.parse import quote
from urllib.parse import parse_qs, urlparse

from app import cache, config, extract, llm, note, pdf_parse, search, settings, summarize, terms, translate

ROOT = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.join(ROOT, "web", "static")
UPLOADS = os.path.join(ROOT, "data", "uploads")
os.makedirs(UPLOADS, exist_ok=True)

MAX_UPLOAD = 80 * 1024 * 1024  # 80MB，够放一篇带图的论文
MAX_JSON_BODY = 2 * 1024 * 1024  # JSON 接口的请求体上限，超过直接 413

# 任务表：进程内内存，够用。重启服务即清空，历史结果在 notes 表里
TASKS: dict[str, dict] = {}
TASK_LOCK = threading.Lock()
LAST_TASK_ID: str | None = None  # 刷新页面后还能接回上一次的结果
# 并发闸门：本机模型受 8GB 显存限制，同时只能跑一个；
# 云端（豆包/DeepSeek）没有显存问题，允许 3 个并行，不必互相等。
_RUN_COND = threading.Condition()
_RUNNING = 0


def _max_parallel() -> int:
    try:
        return 1 if llm._cfg()["backend"] == "ollama" else 3
    except Exception:
        return 1


def _is_forced(tid: str | None) -> bool:
    if not tid:
        return False
    with TASK_LOCK:
        return bool(TASKS.get(tid, {}).get("force"))


def _slot_acquire(tid: str | None = None) -> None:
    """拿一个并发名额。满了就排队，并把状态回写给前端。

    用户点「强制立即开始」会把任务标记成 force，这里直接放行（可能超限，
    是用户主动要求的，优先级高于排队公平）。
    """
    global _RUNNING
    with _RUN_COND:
        if _RUNNING >= _max_parallel() and not _is_forced(tid):
            if tid:
                _update(tid, status="queued", stage="排队中", stage_index=0)
            while _RUNNING >= _max_parallel() and not _is_forced(tid):
                _RUN_COND.wait(timeout=1.0)
        _RUNNING += 1


def _slot_release() -> None:
    global _RUNNING
    with _RUN_COND:
        _RUNNING = max(0, _RUNNING - 1)
        _RUN_COND.notify_all()


def _lan_ip() -> str:
    """本机在局域网里的地址。UDP connect 不会真的发包，只用来让系统选出口网卡。"""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("223.5.5.5", 80))
        return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"
    finally:
        s.close()


def _decode_cmd(data: bytes) -> str:
    """netsh 的输出在不同系统语言/版本下可能是 UTF-8 或 GBK，两种都试。"""
    for enc in ("utf-8", "gbk"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", "ignore")


DIFFICULTY_LABELS = {1: "入门", 2: "偏易", 3: "中等", 4: "偏难", 5: "很难"}

_DIFFICULTY_SYSTEM = (
    "你是学术论文的难度评估助手。根据论文标题、摘要和方法要点，给出 1~5 的阅读难度，"
    "评判依据是「读者需要具备多少前置知识才能读懂」：\n"
    "1=入门（科普级，无需专业背景）\n"
    "2=偏易（只需本科基础课）\n"
    "3=中等（需要该方向的基础概念）\n"
    "4=偏难（需要熟悉该子领域的常用方法与符号）\n"
    "5=很难（需要深厚的领域积累，或数学推导密集）\n"
    "只输出 JSON：{\"level\": 1-5, \"reason\": \"20 字以内说明为什么\"}"
)


def _rate_difficulty(title: str, abstract: str, method: str = "") -> tuple[int, str]:
    """让模型给一个难度分。失败就返回 0（未评），不阻塞主流程。"""
    text = (abstract or "")[:1800]
    if not text.strip():
        return 0, ""
    try:
        data = llm.chat_json(
            [
                {"role": "system", "content": _DIFFICULTY_SYSTEM},
                {
                    "role": "user",
                    "content": f"标题：{title or '未知'}\n\n摘要：{text}\n\n方法要点：{(method or '')[:600]}",
                },
            ],
            timeout=60,
            max_tokens=200,
        )
        level = int(data.get("level") or 0)
        level = max(1, min(5, level)) if level else 0
        return level, str(data.get("reason") or "")[:60]
    except Exception:
        return 0, ""


def _prune_uploads(keep_days: int = 7, keep_files: int = 120) -> int:
    """清理上传目录里没人再用的临时文件。

    上传成功会留一份在 data/uploads，久了越堆越多。规则：
      - 超过 keep_days 天没动过 → 删
      - 总量超过 keep_files 个 → 从最旧的删
    笔记里引用过的 PDF 一律不动（否则历史论文的「重新翻译」会失效）。
    """
    try:
        if not os.path.isdir(UPLOADS):
            return 0
        keep_names = set()
        for n in note.list_notes():
            p = n.get("paper_path") or ""
            if p:
                keep_names.add(os.path.basename(p))

        now = time.time()
        items = []
        for name in os.listdir(UPLOADS):
            full = os.path.join(UPLOADS, name)
            if not os.path.isfile(full):
                continue
            try:
                st = os.stat(full)
            except OSError:
                continue
            items.append((st.st_mtime, name, full))

        items.sort()
        removed = 0
        survivors = []
        for mtime, name, full in items:
            too_old = (now - mtime) > keep_days * 86400
            if name in keep_names:
                survivors.append((mtime, name, full))
                continue
            if too_old:
                try:
                    os.remove(full)
                    removed += 1
                except OSError:
                    pass
            else:
                survivors.append((mtime, name, full))

        # 还超量就继续从最旧的删
        excess = len(survivors) - keep_files
        for mtime, name, full in survivors:
            if excess <= 0:
                break
            if name in keep_names:
                continue
            try:
                os.remove(full)
                removed += 1
                excess -= 1
            except OSError:
                pass
        return removed
    except Exception:
        return 0


def _wifi_info() -> dict:
    """当前连的 WiFi 名称。校园网/公共 WiFi 常开客户端隔离，手机连不上本机。"""
    info = {"ssid": "", "signal": ""}
    try:
        out = _decode_cmd(
            subprocess.run(["netsh", "wlan", "show", "interfaces"], capture_output=True).stdout
        )
        for line in out.splitlines():
            s = line.strip()
            if s.startswith("SSID") and "BSSID" not in s:
                info["ssid"] = s.split(":", 1)[-1].strip()
            elif s.startswith("信号") or s.lower().startswith("signal"):
                info["signal"] = s.split(":", 1)[-1].strip()
    except Exception:
        pass
    return info


def _firewall_state(port: int) -> dict:
    """查 Windows 防火墙是否放行了这个端口。

    手机扫码连不上，九成是这里：WLAN 常被识别为「公用网络」，
    默认 BlockInbound，浏览器能开本机页面但手机连不进来。
    """
    rule = f"PaperReader {port}"
    info = {"rule": False, "profile": "", "blocked": None, "port": port}
    try:
        out = _decode_cmd(
            subprocess.run(
                ["netsh", "advfirewall", "firewall", "show", "rule", f"name={rule}"],
                capture_output=True,
            ).stdout
        )
        # 有规则时输出里会带规则名；没有时是一句"没有与指定标准相匹配的规则"
        info["rule"] = rule in out
    except Exception:
        pass
    try:
        out = _decode_cmd(
            subprocess.run(
                ["netsh", "advfirewall", "show", "currentprofile"], capture_output=True
            ).stdout
        )
        for name in ("公用", "专用", "域"):
            if f"{name}配置文件" in out:
                info["profile"] = name
                break
        info["blocked"] = "BlockInbound" in out
    except Exception:
        pass
    return info


# ---------------------------------------------------------------- 任务执行


def _media_url(path: str) -> str:
    """data/media/... → /media/...，给前端用。"""
    try:
        rel = os.path.relpath(path, os.path.join(config.DATA_DIR, "media"))
        return "/media/" + rel.replace("\\", "/")
    except Exception:
        return ""


def _section_media(paper, idx: int) -> dict:
    """把某章节覆盖的页里的插图、整页快照整理成前端能直接用的 URL 列表。"""
    sec = paper.sections[idx]
    nxt = paper.sections[idx + 1].page if idx + 1 < len(paper.sections) else paper.page_count + 1
    # 同一页上常有多个章节，end 至少要比 start 大 1，否则这一节拿不到任何原页
    start = sec.page
    end = max(start + 1, min(nxt, paper.page_count + 1))

    figs, snaps = [], []
    for pno in range(start, end):
        for f in paper.figures.get(pno, []):
            figs.append(
                {
                    "page": pno,
                    "url": _media_url(f),
                    "caption": paper.captions.get(f, ""),
                }
            )
        if pno in paper.page_images:
            snaps.append({"page": pno, "url": _media_url(paper.page_images[pno])})
    return {"figures": figs, "page_images": snaps}


def _translate_remaining(tid: str) -> None:
    """补译当前任务里还没翻译的章节。

    为什么单独做：解析和翻译分开之后，用户可以先用"仅摘要"快速看，
    觉得值得再补译，不必从头重跑（译文有缓存，补译只花没翻过的那部分）。
    """
    _slot_acquire(tid)
    try:
        with TASK_LOCK:
            t = TASKS.get(tid)
            if not t:
                return
            snapshot = [
                (i, s["kind"], list(s.get("paras") or []))
                for i, s in enumerate(t["sections"])
            ]
        skip = ("references", "acknowledg", "front")
        todo = [
            i
            for i, kind, paras in snapshot
            if kind not in skip and not any(p.get("translation") for p in paras)
        ]
        if not todo:
            _update(tid, status="done", stage="完成", progress=1.0)
            return

        _update(tid, status="running", stage="补译", stage_index=2, progress=0.0)
        for n, idx in enumerate(todo, start=1):
            with TASK_LOCK:
                paras = list((TASKS[tid]["sections"][idx].get("paras") or []))
            src = [{"page": p.get("page"), "text": p.get("source")} for p in paras]
            if not src:
                continue
            try:
                r = translate.translate_paragraphs(src, should_stop=lambda: False)
                with TASK_LOCK:
                    TASKS[tid]["sections"][idx]["paras"] = r["paras"]
                    TASKS[tid]["sections"][idx]["term_rate"] = r["term_rate"]
                    TASKS[tid]["sections"][idx]["violations"] = r["violations"]
            except Exception as exc:
                with TASK_LOCK:
                    TASKS[tid]["sections"][idx]["error"] = f"{type(exc).__name__}: {exc}"
            _update(tid, progress=round(n / len(todo), 3))
        _update(tid, status="done", stage="完成", progress=1.0)
        _persist_snapshot(tid)
    finally:
        _slot_release()


def _pdf_hash(pdf_path: str) -> str:
    """按文件内容算稳定哈希，用于跨次打开复用同一篇论文的快照。"""
    try:
        with open(pdf_path, "rb") as f:
            return hashlib.md5(f.read()).hexdigest()[:16]
    except OSError:
        return ""


def _persist_snapshot(tid: str) -> None:
    """把已完成的任务快照写进 SQLite，供后续再次打开或历史笔记秒开。"""
    with TASK_LOCK:
        t = TASKS.get(tid)
        if not t or not t.get("sections"):
            return
        snap = json.loads(json.dumps(t))
    pdf_hash = snap.get("pdf_hash") or _pdf_hash(snap.get("pdf") or "")
    if not pdf_hash:
        return
    try:
        note.save_snapshot(
            pdf_hash,
            snap.get("note_id"),
            snap,
            model=llm.model_name(),
            terms_ver=cache.terms_version(),
        )
    except Exception:
        pass


def _task_from_snapshot(snap: dict) -> str:
    """把历史快照装入进程内存任务表，返回新 task_id（前端秒开三栏）。"""
    global LAST_TASK_ID
    tid = uuid.uuid4().hex[:12]
    # 读一次笔记表，确保正文与批注是用户最新编辑过的版本
    note_md = snap.get("note_md") or ""
    diff_level, diff_reason = 0, ""
    if snap.get("note_id"):
        row = note.load(int(snap["note_id"]))
        if row:
            if row.get("note_md") is not None:
                note_md = row["note_md"]
            diff_level = int(row.get("difficulty") or 0)
            diff_reason = row.get("difficulty_note") or ""
    cur_terms = cache.terms_version()
    cur_model = llm.model_name()
    snap_terms = snap.get("snapshot_terms_ver") or ""
    snap_model = snap.get("snapshot_model") or ""
    stale = bool(
        (snap_terms and snap_terms != cur_terms) or (snap_model and snap_model != cur_model)
    )
    with TASK_LOCK:
        LAST_TASK_ID = tid
        TASKS[tid] = {
            "id": tid,
            "pdf": snap.get("pdf") or "",
            "pdf_hash": snap.get("pdf_hash") or "",
            "title": snap.get("title") or "历史论文",
            "pages": snap.get("pages") or 0,
            "backend": snap.get("backend") or "",
            "ocr_used": bool(snap.get("ocr_used")),
            "status": "done",
            "stage": "已恢复历史记录",
            "stage_index": 4,
            "stage_total": 4,
            "progress": 1.0,
            "sections": snap.get("sections") or [],
            "elements": snap.get("elements"),
            "summary": snap.get("summary") or "",
            "note_md": note_md,
            "note_id": snap.get("note_id"),
            "difficulty": diff_level,
            "difficulty_note": diff_reason,
            "progress_read": note.latest_progress(
                int(snap["note_id"]) if snap.get("note_id") else None,
                snap.get("pdf") or "",
            ),
            "timings": snap.get("timings") or {},
            "error": "",
            "started": datetime.now().strftime("%H:%M:%S"),
            "from_snapshot": True,
            "snapshot_stale": stale,
            "snapshot_updated_at": snap.get("snapshot_updated_at") or "",
        }
    return tid


def _new_task(pdf_path: str, kinds: list[str]) -> str:
    global LAST_TASK_ID
    tid = uuid.uuid4().hex[:12]
    # 上传时为了防重名加了时间戳前缀，展示时要还原成人能读的论文名
    base = re.sub(r"^[0-9a-f]{10,}_", "", os.path.basename(pdf_path))
    title = os.path.splitext(base)[0]
    p_hash = _pdf_hash(pdf_path)
    with TASK_LOCK:
        LAST_TASK_ID = tid
        done_ids = [
            k
            for k, v in TASKS.items()
            if v.get("status") in ("done", "error", "cancelled")
        ]
        while len(done_ids) >= 20:
            TASKS.pop(done_ids.pop(0), None)
        TASKS[tid] = {
            "id": tid,
            "pdf": pdf_path,
            "pdf_hash": p_hash,
            "title": title,
            "status": "running",
            "stage": "解析",
            "stage_index": 1,
            "stage_total": 4,
            "progress": 0.0,
            "sections": [],
            "elements": None,
            "summary": "",
            "note_md": "",
            "note_id": None,
            "timings": {},
            "error": "",
            "started": datetime.now().strftime("%H:%M:%S"),
        }
    return tid


def _update(tid: str, **kw) -> None:
    with TASK_LOCK:
        if tid in TASKS:
            TASKS[tid].update(kw)


def _run_task(tid: str, pdf_path: str, kinds: list[str], title: str = "", backend: str = "") -> None:
    """后台跑完整链路。每个阶段都回写进度，前端轮询即可。

    只允许一个任务同时跑（本地 8GB 显存扛不住并行），后来的排队等。
    """
    def cancelled() -> bool:
        with TASK_LOCK:
            return bool(TASKS.get(tid, {}).get("cancel"))

    _slot_acquire(tid)
    # 排队期间用户点了暂停/取消：不要排到队了再白跑一遍
    if cancelled():
        _update(tid, status="cancelled", stage="已取消")
        _slot_release()
        return

    try:
        timings: dict[str, float] = {}
        # 1) 解析
        t0 = time.perf_counter()
        paper = pdf_parse.parse_pdf(pdf_path, backend=backend or config.PDF_BACKEND)
        timings["解析"] = time.perf_counter() - t0
        if paper.needs_ocr and not paper.ocr_used:
            _update(tid, status="error", error="扫描件识别失败，可能是图片质量太低")
            return

        sections = []
        for i, s in enumerate(paper.sections):
            media = _section_media(paper, i)
            # 版面流：正文 / 表格 / 插图 / 公式按原位置混排；图片路径转成 URL
            flow = []
            for item in s.flow:
                it = dict(item)
                if it["type"] in ("figure", "formula", "table") and it.get("path"):
                    it["url"] = _media_url(it.pop("path"))
                flow.append(it)
            sections.append(
                {
                    "kind": s.kind,
                    "title": s.title,
                    "page": s.page,
                    "chars": s.char_count,
                    "text": s.text.strip(),
                    # 先把原文段落填进去：没翻译的章节也该能读英文，而不是一片空白
                    "paras": [
                        {
                            "page": p.get("page", s.page),
                            "source": p.get("text", ""),
                            "translation": "",
                            "aligned": True,
                            "cached": False,
                        }
                        for p in (s.paras or [{"page": s.page, "text": s.text}])
                    ],
                    "tables": s.tables,
                    "flow": flow,
                    "figures": media["figures"],
                    "page_images": media["page_images"],
                    "term_rate": None,
                    "violations": 0,
                    "chunks": 0,
                    "seconds": 0.0,
                    "cache_hits": 0,
                }
            )
        _update(
            tid,
            sections=sections,
            pages=paper.page_count,
            backend=paper.backend,
            ocr_used=paper.ocr_used,
            timings=dict(timings),
            status="running",
            stage="翻译",
            stage_index=2,
            progress=0.05,
        )

        # 2) 翻译：按章节推进，章节内按段落推进，前端能边翻边读
        if "*" in kinds:
            # 全文 = 除参考文献/致谢/题名页外的所有章节，包括版面模型认不出名字的 other
            # 题名页是标题、作者、邮箱，翻了只会出现"Kaiming He → Kaiming He"这种噪音
            skip = ("references", "acknowledg", "front")
            targets = [i for i, s in enumerate(sections) if s["kind"] not in skip]
        else:
            targets = [i for i, s in enumerate(sections) if s["kind"] in kinds]
        if not targets:
            targets = [i for i, s in enumerate(sections) if s["kind"] in ("abstract",)]
        t0 = time.perf_counter()
        done_units = 0
        total_units = sum(len(paper.sections[i].paras) or 1 for i in targets) or 1
        for idx in targets:
            if cancelled():
                _update(tid, status="cancelled", stage="已取消")
                return
            sec = sections[idx]
            src_section = paper.sections[idx]
            try:
                r = translate.translate_paragraphs(
                    src_section.paras or [{"page": src_section.page, "text": src_section.text}],
                    should_stop=cancelled,
                )
                sec["paras"] = r["paras"]
                sec["term_rate"] = r["term_rate"]
                sec["violations"] = r["violations"]
                sec["chunks"] = r["chunks"]
                sec["seconds"] = r["total_s"]
                sec["cache_hits"] = r["cache_hits"]
                sec["aligned_rate"] = r["aligned_rate"]
            except Exception as exc:
                sec["error"] = f"{type(exc).__name__}: {exc}"
            done_units += len(src_section.paras) or 1
            _update(
                tid,
                sections=sections,
                progress=0.05 + 0.6 * min(done_units / total_units, 1.0),
            )
            if r.get("stopped"):
                # 已译的部分留在 sections 里，点「继续翻译」只补没译的
                _update(
                    tid,
                    sections=sections,
                    status="cancelled",
                    stage="已暂停（已译部分已保留）",
                )
                return
        timings["翻译"] = time.perf_counter() - t0
        _update(tid, timings=dict(timings), stage="要素抽取", stage_index=3, progress=0.7)

        if cancelled():
            _update(tid, status="cancelled", stage="已取消")
            return

        # 3) 抽取
        t0 = time.perf_counter()
        el = extract.extract_elements(paper)
        top = extract.rerank_evidence(el)
        timings["抽取"] = time.perf_counter() - t0
        payload = {
            "fields": {k: v for k, v in el.data.items() if k != "evidence"},
            "evidence": el.evidence_checked,
            "top_evidence": top,
            "report": el.report(),
        }
        _update(tid, elements=payload, timings=dict(timings), stage="生成笔记", stage_index=4, progress=0.85)

        # 4) 笔记
        t0 = time.perf_counter()
        rates = [s["term_rate"] for s in sections if s["term_rate"] is not None]
        md = note.build_note(
            el,
            title or os.path.basename(pdf_path),
            context=summarize.build_context(paper.sections, 5000),
        )
        # 难度标注：AI 先给一版，用户可以在界面上改
        # 摘要优先取 abstract 章节，取不到就用正文开头；方法取要素里的 method
        abs_text = ""
        for _sec in paper.sections:
            if getattr(_sec, "kind", "") == "abstract" and (_sec.text or "").strip():
                abs_text = _sec.text
                break
        if not abs_text.strip():
            abs_text = summarize.build_context(paper.sections, 1500)
        _m = el.data.get("method")
        method_text = " ".join(_m) if isinstance(_m, list) else str(_m or "")
        diff_level, diff_reason = _rate_difficulty(
            title or os.path.basename(pdf_path), abs_text, method_text
        )
        nid = note.save(
            pdf_path,
            title or os.path.basename(pdf_path),
            md,
            el,
            term_rate=sum(rates) / len(rates) if rates else 1.0,
            difficulty=diff_level,
            difficulty_note=diff_reason,
        )
        _update(tid, difficulty=diff_level, difficulty_note=diff_reason, note_id=nid)
        try:
            search.index_note(nid, title or os.path.basename(pdf_path), md)
        except Exception:
            pass
        timings["笔记"] = time.perf_counter() - t0

        _update(
            tid,
            status="done",
            note_md=md,
            note_id=nid,
            timings=dict(timings),
            progress=1.0,
            stage="完成",
        )
        _persist_snapshot(tid)
    except Exception as exc:
        _update(tid, status="error", error=f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
    finally:
        _slot_release()


# ---------------------------------------------------------------- HTTP 层


class Handler(BaseHTTPRequestHandler):
    server_version = "PaperReader/1.0"

    def log_message(self, fmt, *args):  # 静音默认访问日志，只保留自己的
        pass

    # ---------- 工具 ----------

    def _json(self, obj, code: int = 200) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path: str) -> None:
        if not os.path.isfile(path):
            self._json({"error": "not found"}, 404)
            return
        ctype = mimetypes.guess_type(path)[0] or "application/octet-stream"
        with open(path, "rb") as f:
            data = f.read()
        self.send_response(200)
        self.send_header("Content-Type", ctype + ("; charset=utf-8" if ctype.startswith("text/") else ""))
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _body(self) -> dict:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return {}
        if length <= 0 or length > 2 * 1024 * 1024:
            return {}
        # 只收 JSON 请求体：跨站表单（text/plain、form-urlencoded）能绕过 CORS 预检，
        # 直接打到本地接口，所以这里按类型挡一道
        ctype = (self.headers.get("Content-Type") or "").lower()
        if ctype and "json" not in ctype:
            return {}
        raw = self.rfile.read(length)
        try:
            return json.loads(raw.decode("utf-8"))
        except Exception:
            return {}

    def _same_origin(self) -> bool:
        """校验 Origin / Referer 与 Host 一致，防止外部网页跨站调用本地接口。"""
        host = (self.headers.get("Host") or "").strip().lower()
        for hdr in ("Origin", "Referer"):
            val = (self.headers.get(hdr) or "").strip()
            if val:
                netloc = (urlparse(val).netloc or "").lower()
                if netloc and host and netloc != host:
                    return False
        return True

    # ---------- 路由 ----------

    def do_GET(self):
        u = urlparse(self.path)
        path = u.path
        q = parse_qs(u.query)

        if path in ("/", "/index.html"):
            self._file(os.path.join(STATIC, "index.html"))
            return
        if path in ("/mobile", "/mobile.html"):
            self._file(os.path.join(STATIC, "mobile.html"))
            return
        if path == "/api/qr":
            text = (q.get("text") or [""])[0]
            if not text:
                self._json({"error": "text 必填"}, 400)
                return
            try:
                import io

                import qrcode

                img = qrcode.make(text)
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                data = buf.getvalue()
            except Exception as exc:
                self._json({"error": f"生成二维码失败：{exc}"}, 500)
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if path == "/api/lan":
            port = self.server.server_address[1]
            ip = _lan_ip()
            fw = _firewall_state(port)
            self._json(
                {
                    "url": f"http://{ip}:{port}/mobile",
                    "ip": ip,
                    "port": port,
                    "wifi": _wifi_info(),
                    "firewall": fw,
                    # 给用户一键复制：加规则需要管理员权限，程序自己提不了权
                    "fix_cmd": (
                        f'netsh advfirewall firewall add rule name="PaperReader {port}" '
                        f"dir=in action=allow protocol=TCP localport={port}"
                    ),
                }
            )
            return
        if path == "/api/search":
            query = (q.get("q") or [""])[0]
            try:
                top_k = max(1, min(int((q.get("k") or ["5"])[0]), 50))
            except ValueError:
                top_k = 5
            self._json(search.search(query, top_k=top_k))
            return
        if path.startswith("/media/"):
            rel = path[len("/media/"):]
            base = os.path.abspath(os.path.join(config.DATA_DIR, "media"))
            candidate = os.path.abspath(os.path.join(base, rel))
            if (candidate == base or candidate.startswith(base + os.sep)) and os.path.isfile(candidate):
                self._file(candidate)
                return
            self._json({"error": "not found"}, 404)
            return
        if path == "/api/settings":
            self._json(settings.public_view())
            return
        if path == "/api/health":
            cfg = settings.current()
            self._json(
                {
                    "ok": llm.health(),
                    "model": cfg.get("model"),
                    "backend": cfg.get("backend"),
                    "provider": cfg.get("name"),
                    "label": cfg.get("label"),
                    "base_url": cfg.get("base_url"),
                    "terms": len(terms.all_terms()),
                    "target_lng": config.TARGET_LNG,
                    # 前端据此决定「精细」档能不能选：没装 MinerU 时不该让人点了才报错
                    "mineru": pdf_parse.mineru_available(),
                }
            )
            return
        if path == "/api/terms":
            self._json({"terms": terms.all_terms()})
            return
        if path == "/api/terms/export":
            csv_path = os.path.join(ROOT, "data", "glossary_export.csv")
            terms.export_csv(csv_path)
            self._file(csv_path)
            return
        if path == "/api/tasks":
            # 诊断用：卡在"排队中"时看这里，能分清是真在跑还是槽位泄漏
            with TASK_LOCK:
                rows = [
                    {
                        "id": k,
                        "status": v.get("status"),
                        "stage": v.get("stage"),
                        "title": v.get("title"),
                        "progress": v.get("progress"),
                        "cancel": bool(v.get("cancel")),
                    }
                    for k, v in TASKS.items()
                ]
            self._json(
                {
                    "running": _RUNNING,
                    "limit": _max_parallel(),
                    "tasks": rows[-20:],
                }
            )
            return

        if path == "/api/progress":
            qs = parse_qs(u.query)
            nid = qs.get("note_id", [""])[0]
            tid = qs.get("task_id", [""])[0]
            row = None
            if tid:
                with TASK_LOCK:
                    t = TASKS.get(tid) or {}
                row = t.get("progress_read")
                if not row:
                    row = note.latest_progress(t.get("note_id"), t.get("pdf") or "")
            elif nid:
                row = note.latest_progress(int(nid))
            self._json({"progress": row or None})
            return

        if path == "/api/checkin/sync":
            n = note.backfill_reading_log()
            self._json({"ok": True, "added": n})
            return

        if path == "/api/checkin":
            qs = parse_qs(u.query)
            try:
                weeks = max(4, min(53, int(qs.get("weeks", ["26"])[0])))
            except ValueError:
                weeks = 26
            self._json(note.checkin_stats(weeks))
            return

        if path == "/api/notes":
            self._json({"notes": note.list_notes()})
            return
        if path == "/api/image/history":
            self._json({"items": note.list_image_history()})
            return
        m = re.match(r"^/api/image/history/(\d+)$", path)
        if m:
            row = note.load_image_history(int(m.group(1)))
            self._json(row or {"error": "not found"}, 200 if row else 404)
            return
        # 导出笔记：走服务端下载，比前端 blob + a.click() 稳（后者在部分 Chrome 配置下会弹"另存为"且存成空文件）
        m = re.match(r"^/api/note/(\d+)/export$", path)
        if m:
            row = note.load(int(m.group(1)))
            if not row:
                self._json({"error": "not found"}, 404)
                return
            body = row.get("note_md") or ""
            if row.get("user_note"):
                body += "\n\n## 我的批注\n\n" + row["user_note"].strip() + "\n"
            if not body.strip():
                self._json({"error": "这条笔记是空的"}, 404)
                return
            data = body.encode("utf-8")
            fname = re.sub(r'[\\/:*?"<>|]+', "_", (row.get("title") or "note"))[:60] + ".md"
            self.send_response(200)
            self.send_header("Content-Type", "text/markdown; charset=utf-8")
            self.send_header(
                "Content-Disposition",
                f"attachment; filename=note.md; filename*=UTF-8''{quote(fname)}",
            )
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if path.startswith("/api/note/"):
            try:
                nid = int(path.rsplit("/", 1)[-1])
            except ValueError:
                self._json({"error": "invalid id"}, 400)
                return
            row = note.load(nid)
            self._json(row or {"error": "not found"}, 200 if row else 404)
            return
        if path.startswith("/api/task/"):
            tid = path.rsplit("/", 1)[-1]
            if tid == "last":
                tid = LAST_TASK_ID or ""
            with TASK_LOCK:
                task = TASKS.get(tid)
                task = json.loads(json.dumps(task)) if task else None
            if not task:
                self._json({"error": "任务不存在"}, 404)
                return
            self._json(task)
            return

        # 静态资源（css/js/图片）
        rel = path.lstrip("/")
        if rel.startswith("static/"):
            rel = rel[len("static/"):]
        static_base = os.path.abspath(STATIC)
        candidate = os.path.abspath(os.path.join(static_base, rel))
        if (candidate == static_base or candidate.startswith(static_base + os.sep)) and os.path.isfile(candidate):
            self._file(candidate)
            return
        self._json({"error": "not found"}, 404)

    def do_POST(self):
        u = urlparse(self.path)
        path = u.path
        q = parse_qs(u.query)

        if not self._same_origin():
            self._json({"error": "forbidden origin"}, 403)
            return
        if path not in ("/api/upload", "/api/image/translate", "/api/mobile/ocr"):
            ctype = (self.headers.get("Content-Type") or "").lower()
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = 0
            if length > 0 and "application/json" not in ctype:
                self._json({"error": "Content-Type 须为 application/json"}, 415)
                return
            if length > MAX_JSON_BODY:
                # 先把请求体读掉再回错误：否则连接会被客户端写爆，对方只看到断连
                left = min(length, 8 * 1024 * 1024)
                while left > 0:
                    chunk = self.rfile.read(min(65536, left))
                    if not chunk:
                        break
                    left -= len(chunk)
                self.close_connection = True
                self._json({"error": f"请求体过大（上限 {MAX_JSON_BODY // 1024 // 1024}MB）"}, 413)
                return

        if path == "/api/settings":
            data = self._body()
            if data.get("name"):
                payload = {k: v for k, v in data.items() if k != "name"}
                settings.update(data["name"], **payload)
            if data.get("active"):
                settings.set_active(data["active"])
            self._json(settings.public_view())
            return

        if path == "/api/retranslate":
            data = self._body()
            tid = data.get("task_id") or LAST_TASK_ID or ""
            with TASK_LOCK:
                exists = tid in TASKS
            if not exists:
                self._json({"error": "任务不存在"}, 404)
                return
            threading.Thread(target=_translate_remaining, args=(tid,), daemon=True).start()
            self._json({"ok": True, "task_id": tid})
            return

        # 右下角对话框：通用助手，论文 / 总结 / 要素只作参考资料，不限制能问什么
        if path == "/api/chat":
            data = self._body()
            q = (data.get("question") or "").strip()
            tid = data.get("task_id") or LAST_TASK_ID or ""
            quotes = [str(x).strip() for x in (data.get("quotes") or []) if str(x).strip()]
            history = data.get("history") or []
            if not q:
                self._json({"error": "问题不能为空"}, 400)
                return

            with TASK_LOCK:
                t = json.loads(json.dumps(TASKS.get(tid) or {})) if tid else {}

            sys_prompt = (
                "你是用户的 AI 助手，擅长学术与技术问题。用户正在精读一篇论文，"
                "下面给你这篇论文的正文节选、AI 总结和结构化要素作为参考资料。\n"
                "回答原则：\n"
                "1. 用户问什么就答什么，不要因为「论文里没写」就拒绝回答。"
                "通用的方法、原理、背景知识、写作建议、代码实现，都可以正常回答。\n"
                "2. 涉及这篇论文的具体内容时，以参考资料为准；资料里没有的细节，"
                "明确说「论文里没写」，再给出你自己的判断或常识性补充，并标明这是补充。\n"
                "3. 引用论文原文时用「（第 N 页）」标页码。\n"
                "4. 中文回答，结构清晰，该分点就分点，不要空话。"
            )

            parts = []
            if t:
                parts.append(f"论文标题：{t.get('title') or '未知'}")
                secs = [
                    SimpleNamespace(kind=x.get("kind", ""), text=x.get("text") or "")
                    for x in (t.get("sections") or [])
                ]
                ctx = summarize.build_context(secs, 5000) if secs else ""
                if ctx.strip():
                    parts += ["", "【论文正文节选】", ctx]
                if t.get("summary"):
                    parts += ["", "【已生成的八节深度拆解】", str(t["summary"])[:4500]]
                els = t.get("elements") or t.get("fields")
                if els:
                    try:
                        compact = json.dumps(els, ensure_ascii=False)[:2500]
                        parts += ["", "【结构化要素（问题/方法/数据/指标/局限）】", compact]
                    except Exception:
                        pass
            if quotes:
                parts += ["", "【用户选中的原文片段】"]
                parts += [f"- {x}" for x in quotes[:6]]
            if not t:
                parts.append("（用户当前没有打开论文，按普通对话回答即可）")

            msgs = [{"role": "system", "content": sys_prompt}]
            for h in history[-8:]:
                role = "user" if h.get("role") == "user" else "assistant"
                content = str(h.get("content") or "")[:2000]
                if content:
                    msgs.append({"role": role, "content": content})
            msgs.append({"role": "user", "content": "\n".join(parts) + "\n\n我的问题：" + q})


            try:
                answer = llm.chat(msgs, timeout=120, max_tokens=1200)
            except Exception as exc:
                self._json({"error": f"回答失败：{exc}"}, 500)
                return
            self._json({"answer": answer.strip(), "quotes": len(quotes)})
            return

        # 公式解读：点正文里的公式，解释它在干什么、每个符号是什么
        if path == "/api/formula/explain":
            data = self._body()
            latex = (data.get("latex") or "").strip()
            context = (data.get("context") or "").strip()[:1500]
            if not latex:
                self._json({"error": "缺少公式内容"}, 400)
                return
            sys_prompt = (
                "你是学术论文的公式讲解助手。只依据给定的公式与上下文回答，"
                "上下文没写的一律标注「文中未说明」，不要用常识替作者补。\n"
                "输出 Markdown，严格按三部分：\n"
                "### 一句话说明\n"
                "这个公式在做什么，用中文大白话，不超过 60 字。\n"
                "### 符号表\n"
                "用 Markdown 表格逐行列出公式里出现的每个符号：| 符号 | 含义 | 在本文中的取值/说明 |\n"
                "### 为什么这么写\n"
                "2~4 句，说清这样设计的动机或它解决什么问题。"
            )
            user = f"公式 LaTeX：\n{latex}\n\n上下文（公式所在的段落/章节）：\n{context or '（无）'}"
            try:
                md = llm.chat(
                    [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": user},
                    ],
                    timeout=90,
                    max_tokens=900,
                )
            except Exception as exc:
                self._json({"error": f"解读失败：{exc}"}, 500)
                return
            self._json({"explain": md, "latex": latex})
            return

        if path == "/api/summary":
            data = self._body()
            tid = data.get("task_id") or LAST_TASK_ID or ""
            with TASK_LOCK:
                t = json.loads(json.dumps(TASKS.get(tid) or {}))
            if not t:
                self._json({"error": "任务不存在"}, 404)
                return

            secs = [
                SimpleNamespace(kind=s.get("kind", ""), text=s.get("text") or "")
                for s in t.get("sections", [])
            ]
            def _sum_progress(i, total):
                _update(tid, stage=f"总结 {i}/{total} 节")

            try:
                md = summarize.summarize(secs, t.get("title", ""), progress=_sum_progress)
            except Exception as exc:
                self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)
                return
            _update(tid, summary=md)
            if t.get("note_id"):
                try:
                    note.update_snapshot_fields(int(t["note_id"]), summary=md)
                except Exception:
                    pass
            self._json({"summary": md})
            return

        # 强制插队：排队中的任务直接开始（用户嫌等太久时用）
        m = re.match(r"^/api/task/([0-9a-zA-Z]+)/force$", path)
        if m:
            tid = m.group(1)
            with TASK_LOCK:
                t = TASKS.get(tid)
                if not t:
                    self._json({"error": "任务不存在"}, 404)
                    return
                t["force"] = True
            with _RUN_COND:
                _RUN_COND.notify_all()
            self._json({"ok": True})
            return

        # 取消任务：worker 在章节之间检查这个标记
        m = re.match(r"^/api/task/([0-9a-zA-Z]+)/cancel$", path)
        if m:
            tid = m.group(1)
            with TASK_LOCK:
                t = TASKS.get(tid)
                if not t:
                    self._json({"error": "任务不存在"}, 404)
                    return
                t["cancel"] = True
                if t["status"] == "queued":
                    t["status"] = "cancelled"
                    t["stage"] = "已取消"
            self._json({"ok": True})
            return

        # 改笔记正文或批注
        # 难度标注：用户手动改（AI 给的只是初值）
        m = re.match(r"^/api/note/(\d+)/difficulty$", path)
        if m:
            nid = int(m.group(1))
            data = self._body()
            level = int(data.get("level") or 0)
            reason = str(data.get("reason") or "").strip()
            if level and not reason:
                reason = "用户手动标注"
            ok = note.set_difficulty(nid, level, reason)
            # 任务里也同步一份，界面不用刷新就能看到
            with TASK_LOCK:
                for t in TASKS.values():
                    if t.get("note_id") == nid:
                        t["difficulty"] = max(0, min(5, level))
                        t["difficulty_note"] = reason
            self._json({"ok": ok, "level": max(0, min(5, level))})
            return

        # 阅读进度：记到某一节某一段
        if path == "/api/progress":
            data = self._body()
            tid = data.get("task_id") or LAST_TASK_ID or ""
            with TASK_LOCK:
                t = json.loads(json.dumps(TASKS.get(tid) or {})) if tid else {}
            if not t:
                self._json({"error": "没有打开的论文"}, 400)
                return
            secs = t.get("sections") or []
            idx = int(data.get("section_idx") or 0)
            idx = max(0, min(idx, max(0, len(secs) - 1)))
            sec = secs[idx] if secs else {}
            percent = float(data.get("percent") or 0)
            if not percent and secs:
                percent = (idx + 1) / len(secs)
            rid = note.log_progress(
                t.get("note_id"),
                t.get("pdf") or "",
                t.get("title") or "",
                idx,
                sec.get("title") or "",
                int(data.get("page") or sec.get("page") or 0),
                percent,
            )
            with TASK_LOCK:
                if tid in TASKS:
                    TASKS[tid]["progress_read"] = {
                        "section_idx": idx,
                        "section_title": sec.get("title") or "",
                        "page": int(data.get("page") or sec.get("page") or 0),
                        "percent": round(percent, 4),
                        "id": rid,
                    }
            self._json({"ok": True, "id": rid, "percent": round(percent, 4)})
            return

        m = re.match(r"^/api/note/(\d+)$", path)
        if m:
            nid = int(m.group(1))
            data = self._body()
            ok = note.update(
                nid,
                note_md=data.get("note_md"),
                user_note=data.get("user_note"),
            )
            if ok:
                # 同步刷新进程内任务的 note_md，避免刷新页面或 restore() 覆盖回旧版
                if data.get("note_md") is not None:
                    with TASK_LOCK:
                        for t in TASKS.values():
                            if t.get("note_id") == nid:
                                t["note_md"] = data["note_md"]
                    try:
                        note.update_snapshot_fields(nid, note_md=data["note_md"])
                    except Exception:
                        pass
                row = note.load(nid)
                if row:
                    try:
                        search.index_note(nid, row.get("title") or "", row.get("note_md") or "", force=True)
                    except Exception:
                        pass
            self._json({"ok": ok})
            return

        # 从历史笔记秒开完整三栏精读界面（复用 paper_snapshot）
        m = re.match(r"^/api/note/(\d+)/open$", path)
        if m:
            nid = int(m.group(1))
            snap = note.load_snapshot_by_note(nid)
            if not snap:
                self._json({"error": "这条旧笔记没有保存完整阅读快照（升级前生成的记录仅含笔记）"}, 404)
                return
            tid = _task_from_snapshot(snap)
            self._json({"task_id": tid, "from_snapshot": True})
            return

        # 删除单条历史笔记（联动清理快照与检索索引）
        m = re.match(r"^/api/note/(\d+)/delete$", path)
        if m:
            nid = int(m.group(1))
            ok = note.delete_note(nid)
            self._json({"ok": ok})
            return

        # 批量清理历史笔记（mode: "old"=仅无快照旧记录, "all"=清空全部）
        if path == "/api/notes/clear":
            data = self._body()
            only_old = (data.get("mode") or "old") != "all"
            deleted = note.clear_notes(only_without_snapshot=only_old)
            self._json({"deleted": deleted})
            return

        # 删除单条图片翻译历史
        m = re.match(r"^/api/image/history/(\d+)/delete$", path)
        if m:
            ok = note.delete_image_history(int(m.group(1)))
            self._json({"ok": ok})
            return

        # 清空图片翻译历史
        if path == "/api/image/history/clear":
            self._json({"deleted": note.clear_image_history()})
            return

        if path == "/api/cache/clear":
            self._json({"cleared": cache.clear()})
            return

        if path == "/api/upload":
            name = (q.get("name") or ["paper.pdf"])[0]
            name = re.sub(r"[^\w\u4e00-\u9fa5.\-]", "_", os.path.basename(name))
            if not name.lower().endswith(".pdf"):
                name += ".pdf"
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = 0
            if length <= 0:
                self._json({"error": "空文件"}, 400)
                return
            if length > MAX_UPLOAD:
                self._json({"error": "文件超过 80MB"}, 400)
                return
            dest = os.path.join(UPLOADS, f"{uuid.uuid4().hex[:8]}_{name}")
            with open(dest, "wb") as f:
                remaining = length
                while remaining > 0:
                    chunk = self.rfile.read(min(65536, remaining))
                    if not chunk:
                        break
                    f.write(chunk)
                    remaining -= len(chunk)
            # 同一篇论文重复上传不该堆副本：按内容哈希命名，内容相同就复用
            with open(dest, "rb") as f:
                raw_bytes = f.read()
            if not raw_bytes.startswith(b"%PDF-"):
                os.remove(dest)
                self._json({"error": "不是有效的 PDF 文件"}, 400)
                return
            digest = hashlib.md5(raw_bytes).hexdigest()[:10]
            final = os.path.join(UPLOADS, f"{digest}_{name}")
            if os.path.exists(final):
                os.remove(dest)
            else:
                os.replace(dest, final)
            self._json({"path": os.path.relpath(final, ROOT).replace("\\", "/"), "name": name})
            _prune_uploads()  # 顺手清掉过期临时文件，别让目录无限长大
            return

        if path == "/api/run":
            data = self._body()
            pdf_path = data.get("path", "")
            allowed_dirs = (
                os.path.abspath(UPLOADS) + os.sep,
                os.path.abspath(os.path.join(ROOT, "data", "papers")) + os.sep,
            )
            abs_path = os.path.abspath(os.path.join(ROOT, pdf_path))
            if (
                not abs_path.startswith(allowed_dirs)
                or not os.path.isfile(abs_path)
                or not abs_path.lower().endswith(".pdf")
            ):
                self._json({"error": "PDF 路径无效"}, 400)
                return
            kinds = data.get("kinds") or ["*"]
            backend = (data.get("backend") or "").strip()
            force = bool(data.get("force"))
            if not force:
                snap = note.load_snapshot_by_hash(_pdf_hash(abs_path))
                if snap:
                    # 更新为当前有效路径，便于后续按需点「重新解析翻译」
                    snap["pdf"] = abs_path
                    tid = _task_from_snapshot(snap)
                    self._json({"task_id": tid, "from_snapshot": True})
                    return
            tid = _new_task(abs_path, kinds)
            title = TASKS[tid]["title"]
            threading.Thread(
                target=_run_task, args=(tid, abs_path, kinds, title, backend), daemon=True
            ).start()
            self._json({"task_id": tid, "from_snapshot": False})
            return

        if path == "/api/terms":
            data = self._body()
            if not data.get("source") or not data.get("target"):
                self._json({"error": "source 与 target 必填"}, 400)
                return
            tid = terms.add_term(
                data["source"],
                data["target"],
                domain=data.get("domain") or "general",
                definition=data.get("definition") or "",
                mode=data.get("mode") or "force",
                origin="manual",
                tgt_lng=data.get("tgt_lng") or "",
            )
            self._json({"id": tid})
            return

        if path == "/api/terms/delete":
            data = self._body()
            src = (data.get("source") or "").strip()
            if not src:
                self._json({"error": "source 必填"}, 400)
                return
            n = terms.delete_term(src)
            self._json({"deleted": n})
            return

        # 图片翻译：上传一张图 → OCR → 翻译，一步到位（替代原来的手机拍照通道）
        if path == "/api/image/translate":
            name = (q.get("name") or ["image.png"])[0]
            name = re.sub(r"[^\w.\-]", "_", os.path.basename(name)) or "image.png"
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = 0
            if length <= 0:
                self._json({"error": "空文件"}, 400)
                return
            if length > MAX_UPLOAD:
                self._json({"error": "图片超过 80MB"}, 400)
                return
            dest = os.path.join(UPLOADS, f"img_{uuid.uuid4().hex[:8]}_{name}")
            with open(dest, "wb") as f:
                remaining = length
                while remaining > 0:
                    chunk = self.rfile.read(min(65536, remaining))
                    if not chunk:
                        break
                    f.write(chunk)
                    remaining -= len(chunk)

            # 小图先放大再 OCR：手机截图、论文插图往往只有几百像素宽，
            # 直接识别掉字严重；放大 1.5 倍后再认，准确率明显提升
            thumb = ""
            try:
                from PIL import Image

                img = Image.open(dest).convert("RGB")
                w, h = img.size
                if w < 900:
                    scale = min(2.0, 1200 / max(w, 1))
                    img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
                    up = dest.rsplit(".", 1)[0] + "_up.png"
                    img.save(up, "PNG")
                    dest = up
                t = img.copy()
                t.thumbnail((180, 180))
                buf = io.BytesIO()
                t.save(buf, "PNG")
                thumb = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
            except Exception:
                pass  # 预处理失败不影响主流程，原图照样能 OCR

            t0 = time.perf_counter()
            try:
                text = pdf_parse.ocr_image(dest)
            except Exception as exc:
                self._json({"error": f"OCR 失败：{exc}"}, 500)
                return
            finally:
                try:
                    os.remove(dest)
                except OSError:
                    pass
            if not text.strip():
                self._json({"error": "这张图里没认出文字"}, 200)
                return

            # 走 translate_text 分块翻译（而非编号逐段模式），避免 OCR 文本换行导致 [1] 编号截断漏译
            try:
                r = translate.translate_text(text)
            except Exception as exc:
                self._json(
                    {
                        "error": f"翻译失败：{exc}",
                        "text": text,
                        "seconds": round(time.perf_counter() - t0, 1),
                    },
                    200,
                )
                return

            elapsed = round(time.perf_counter() - t0, 1)
            tr_text = r.get("full_text", "")
            hist_id = None
            try:
                hist_id = note.save_image_history(
                    name=name,
                    src_text=text,
                    dst_text=tr_text,
                    chars=len(text),
                    term_rate=r.get("term_rate"),
                    seconds=elapsed,
                )
            except Exception:
                pass

            self._json(
                {
                    "id": hist_id,
                    "name": name,
                    "text": text,
                    "translation": tr_text,
                    "chunks": len(r.get("chunks") or []),
                    "chars": len(text),
                    "seconds": elapsed,
                    "term_rate": r.get("term_rate"),
                    "thumb": thumb,
                }
            )
            return

        if path == "/api/mobile/ocr":
            name = (q.get("name") or ["photo.jpg"])[0]
            name = re.sub(r"[^\w.\-]", "_", os.path.basename(name)) or "photo.jpg"
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = 0
            if length <= 0:
                self._json({"error": "空文件"}, 400)
                return
            if length > MAX_UPLOAD:
                self._json({"error": "图片过大"}, 400)
                return
            dest = os.path.join(UPLOADS, f"shot_{uuid.uuid4().hex[:8]}_{name}")
            with open(dest, "wb") as f:
                remaining = length
                while remaining > 0:
                    chunk = self.rfile.read(min(65536, remaining))
                    if not chunk:
                        break
                    f.write(chunk)
                    remaining -= len(chunk)
            # 小图先放大再 OCR：手机截图、论文插图往往只有几百像素宽，
            # 直接识别掉字严重；放大 1.5 倍后再认，准确率明显提升
            thumb = ""
            try:
                from PIL import Image

                img = Image.open(dest).convert("RGB")
                w, h = img.size
                if w < 900:
                    scale = min(2.0, 1200 / max(w, 1))
                    img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
                    up = dest.rsplit(".", 1)[0] + "_up.png"
                    img.save(up, "PNG")
                    dest = up
                t = img.copy()
                t.thumbnail((180, 180))
                buf = io.BytesIO()
                t.save(buf, "PNG")
                thumb = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
            except Exception:
                pass  # 预处理失败不影响主流程，原图照样能 OCR

            t0 = time.perf_counter()
            try:
                text = pdf_parse.ocr_image(dest)
            except Exception as exc:
                self._json({"error": f"OCR 失败：{exc}"}, 500)
                return
            finally:
                try:
                    os.remove(dest)
                except OSError:
                    pass
            self._json(
                {
                    "text": text,
                    "chars": len(text),
                    "seconds": round(time.perf_counter() - t0, 1),
                }
            )
            return

        if path == "/api/mobile/translate":
            data = self._body()
            text = (data.get("text") or "").strip()
            if not text:
                self._json({"error": "text 必填"}, 400)
                return
            try:
                r = translate.translate_text(text)
            except Exception as exc:
                self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)
                return
            self._json(
                {
                    "zh": r["full_text"],
                    "chunks": len(r["chunks"]),
                    "term_rate": r["term_rate"],
                    "seconds": r["total_s"],
                }
            )
            return

        if path == "/api/search/index":
            self._json(search.index_all(force=bool((self._body() or {}).get("force"))))
            return

        if path == "/api/terms/candidates":
            data = self._body()
            text = (data.get("text") or "").strip()
            if not text:
                self._json({"error": "text 必填"}, 400)
                return
            try:
                cands = terms.extract_candidates(text, limit=int(data.get("limit") or 12))
            except Exception as exc:
                self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)
                return
            self._json({"candidates": cands})
            return

        if path == "/api/terms/accept":
            data = self._body()
            cands = data.get("candidates") or []
            n = terms.accept_candidates(cands, domain=data.get("domain") or "general")
            self._json({"accepted": n})
            return

        self._json({"error": "not found"}, 404)


def main() -> int:
    ap = argparse.ArgumentParser(description="本地网页界面")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1", help="默认只监听本机")
    ap.add_argument(
        "--lan",
        action="store_true",
        help="同时允许局域网访问（手机拍照通道需要），会监听 0.0.0.0",
    )
    args = ap.parse_args()
    host = "0.0.0.0" if args.lan else args.host

    # 模型连通性检查放后台跑：云端不通时（代理、断网）不该把启动卡住几十秒
    probe = {"ok": None}

    def _ping():
        try:
            probe["ok"] = llm.health()
        except Exception:
            probe["ok"] = False

    th = threading.Thread(target=_ping, daemon=True)
    th.start()
    th.join(6)
    if probe["ok"] is False:
        print(f"[警告] 模型服务 {config.BASE_URL} 没响应，界面能打开但跑不了任务")
        print('       本机：export OLLAMA_MODELS="E:/模型" && "/e/模型/Ollama/ollama.exe" serve')
    elif probe["ok"] is None:
        print("[提示] 模型连通性检查超时，界面照常启动（可能是代理或网络问题）")

    # 启动时给笔记建索引：没有索引的话跨文献检索是空的，用户会以为功能坏了
    def _index():
        try:
            stat = search.index_all()
            if stat["indexed"]:
                print(f"检索索引：新增 {stat['indexed']} 条笔记 / {stat['chunks']} 个小节")
        except Exception as exc:
            print(f"[警告] 建检索索引失败：{exc}")

    threading.Thread(target=_index, daemon=True).start()

    # 启动时清一次上传缓存（超过 7 天或超过 120 个的旧文件）
    threading.Thread(target=_prune_uploads, daemon=True).start()
    # 把历史笔记补录成阅读记录，日历才能显示以前读过的论文
    threading.Thread(target=note.backfill_reading_log, daemon=True).start()

    srv = ThreadingHTTPServer((host, args.port), Handler)
    print(f"界面已启动：http://127.0.0.1:{args.port}")
    if args.lan:
        print(f"局域网：http://{_lan_ip()}:{args.port}")
    else:
        print("（需局域网访问时加 --lan 启动）")
    _c = llm.current_label() if hasattr(llm, "current_label") else config.MAIN_MODEL
    print(f"模型：{_c}　术语库：{len(terms.all_terms())} 条")
    print("Ctrl+C 停止")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
