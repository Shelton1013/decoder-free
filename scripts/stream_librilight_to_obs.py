#!/usr/bin/env python3
"""Zero-Tar-Disk Streaming Downloader -> On-the-Fly Tar Extractor -> Huawei OBS Uploader -> Auto Cleaner.

Designed specifically for streaming `https://dl.fbaipublicfiles.com/librilight/data/large.tar` (~3.05 TB, 51,934h)
into Huawei Cloud OBS (`obs://<bucket>/<prefix>/`) when:
  1. Huawei OBS cannot extract `.tar` archives in-place and cannot delete uploaded `.tar` files;
  2. Neither OBS nor the local relay/compute server has `6.1 TB` to hold `large.tar` + extracted audio;
  3. Local staging disk may only have `10 ~ 30 GB` of free space!

How it works:
  - **0-Byte `.tar` on Disk + Multi-Thread HTTP `Range` Prefetch (`--dl-threads 8`)**:
    Fetches consecutive `16 MB` HTTP `Range` blocks in parallel into a tiny bounded RAM ring-buffer (`~128 MB`),
    saturating international bandwidth (`8x~16x` faster than single-connection `curl`) without ever writing
    `large.tar` to disk.
  - **On-the-Fly `512`-Byte Exact Tar Unpacking + Double-Slot Pipelining (`2 x --batch-gb`)**:
    Unpacks complete `.flac` (and `.json`) files directly into `<work-dir>/slot_{0|1}/large/<spk>/<book>/...`.
    As soon as a slot reaches `--batch-gb` (default `5.0 GB`), a background uploader thread uploads that batch
    to Huawei OBS (`obsutil cp -r -f -flat` / `moxing` / `esdk-obs-python` / mounted FS), verifies **0 failed files**,
    atomically saves the exact `512`-byte tar header byte offset to `<work-dir>/obs_stream_checkpoint.json`,
    and **immediately `rm -rf` deletes the local batch** — while the next `5 GB` batch downloads simultaneously!
  - **Peak Local Disk Usage**: Strictly `<= 2 x --batch-gb` (e.g. `<= 10 GB` local disk for the entire `3.05 TB`!).
  - **Lossless Byte-Exact Resume**: Interrupt (`Ctrl+C`) or network failure at `1.8 TB` resumes seamlessly from
    the exact confirmed `512`-byte tar record offset via `HTTP 206 Range`, with zero duplicate OBS storage and
    zero OBS delete operations ever needed.
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import json
import os
from pathlib import Path
import queue
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from typing import Dict, List, Optional, Tuple
import urllib.error
import urllib.request


DEFAULT_LARGE_TAR_URL = "https://dl.fbaipublicfiles.com/librilight/data/large.tar"
TAR_BLOCK = 512


def fmt_gb(num_bytes: int) -> str:
    return f"{num_bytes / (1024 ** 3):.2f} GB"


def probe_remote_size(url: str, timeout: int = 30, retries: int = 5) -> int:
    """Probe remote `.tar` byte length and verify HTTP `Range` support (`206 Partial Content`)."""
    last_err: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "Range": "bytes=0-511",
                    "User-Agent": "LibriLight-OBS-Streamer/1.0",
                },
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                cr = resp.headers.get("Content-Range", "")
                if resp.status == 206 and "/" in cr:
                    total_str = cr.split("/")[-1].strip()
                    if total_str.isdigit():
                        return int(total_str)
                cl = resp.headers.get("Content-Length", "")
                if cl.isdigit() and resp.status == 200:
                    raise RuntimeError(
                        f"Remote server returned HTTP 200 instead of 206 for Range request on {url}; Range resume unsupported."
                    )
        except Exception as e:
            last_err = e
            time.sleep(min(15, 2 ** attempt))
    raise RuntimeError(f"Failed to probe remote size / HTTP Range support for {url}: {last_err}")


def fetch_range_block(
    url: str,
    start: int,
    end_inclusive: int,
    timeout: int = 45,
    retries: int = 8,
    stop_event: Optional[threading.Event] = None,
) -> bytes:
    """Download exact byte slice `[start, end_inclusive]` with automatic per-chunk exponential retry."""
    expected_len = end_inclusive - start + 1
    last_err: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        if stop_event is not None and stop_event.is_set():
            raise InterruptedError("Download cancelled by stop_event.")
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "Range": f"bytes={start}-{end_inclusive}",
                    "User-Agent": "LibriLight-OBS-Streamer/1.0",
                },
            )
            chunks: List[bytes] = []
            got = 0
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status != 206:
                    raise RuntimeError(f"Expected HTTP 206 Partial Content, got HTTP {resp.status}")
                while got < expected_len:
                    if stop_event is not None and stop_event.is_set():
                        raise InterruptedError("Download cancelled by stop_event.")
                    buf = resp.read(min(262_144, expected_len - got))
                    if not buf:
                        break
                    chunks.append(buf)
                    got += len(buf)
            data = b"".join(chunks)
            if len(data) != expected_len:
                raise IOError(f"Short HTTP Range read: got {len(data)} / {expected_len} bytes at offset {start}")
            return data
        except InterruptedError:
            raise
        except Exception as e:
            last_err = e
            wait_s = min(30.0, 1.5 * (2 ** min(attempt - 1, 5)))
            print(
                f"  [DL-RETRY {attempt}/{retries}] Range {start}..{end_inclusive} failed ({e}); retrying in {wait_s:.1f}s ...",
                flush=True,
            )
            time.sleep(wait_s)
    raise RuntimeError(f"Exhausted {retries} retries fetching bytes {start}..{end_inclusive}: {last_err}")


class ParallelRangeReader:
    """Multi-threaded HTTP `Range` stream reader using a bounded RAM window (`0` bytes on disk).

    Tracks exact byte `self.offset` inside the remote `.tar` archive at all times.
    """

    def __init__(
        self,
        url: str,
        start_offset: int,
        total_size: int,
        dl_threads: int = 8,
        chunk_mb: int = 16,
        timeout: int = 45,
        retries: int = 8,
        stop_event: Optional[threading.Event] = None,
    ):
        if start_offset % TAR_BLOCK != 0:
            raise ValueError(f"start_offset ({start_offset}) must be aligned to {TAR_BLOCK} bytes!")
        self.url = url
        self.offset = start_offset
        self.total_size = total_size
        self.dl_threads = max(1, int(dl_threads))
        self.chunk_bytes = max(1, int(chunk_mb)) * 1024 * 1024
        # Keep chunk_bytes a multiple of 512
        self.chunk_bytes = (self.chunk_bytes // TAR_BLOCK) * TAR_BLOCK
        self.timeout = timeout
        self.retries = retries
        self.stop_event = stop_event

        self._pool = ThreadPoolExecutor(max_workers=self.dl_threads, thread_name_prefix="range_dl")
        self._inflight: Dict[int, Future[bytes]] = {}
        self._next_schedule_offset = start_offset
        self._cur_buf = b""
        self._cur_pos = 0
        self._closed = False
        self._max_prefetch = self.dl_threads * 2
        self._schedule_ahead()

    def _schedule_ahead(self) -> None:
        while (
            not self._closed
            and len(self._inflight) < self._max_prefetch
            and self._next_schedule_offset < self.total_size
        ):
            if self.stop_event is not None and self.stop_event.is_set():
                break
            st = self._next_schedule_offset
            ed = min(self.total_size - 1, st + self.chunk_bytes - 1)
            self._inflight[st] = self._pool.submit(
                fetch_range_block, self.url, st, ed, self.timeout, self.retries, self.stop_event
            )
            self._next_schedule_offset = ed + 1

    def read_exact(self, n: int) -> bytes:
        """Read exact `n` bytes (or fewer ONLY at true remote EOF) and advance `self.offset`."""
        if n <= 0:
            return b""
        out: List[bytes] = []
        rem = n
        while rem > 0:
            avail = len(self._cur_buf) - self._cur_pos
            if avail > 0:
                take = min(avail, rem)
                out.append(self._cur_buf[self._cur_pos : self._cur_pos + take])
                self._cur_pos += take
                self.offset += take
                rem -= take
                if self._cur_pos == len(self._cur_buf):
                    self._cur_buf = b""
                    self._cur_pos = 0
                continue

            if self.offset >= self.total_size:
                break

            # Fetch next contiguous scheduled block
            block_start = self.offset
            fut = self._inflight.pop(block_start, None)
            if fut is None:
                ed = min(self.total_size - 1, block_start + self.chunk_bytes - 1)
                self._cur_buf = fetch_range_block(
                    self.url, block_start, ed, self.timeout, self.retries, self.stop_event
                )
            else:
                self._cur_buf = fut.result()
            self._cur_pos = 0
            self._schedule_ahead()

        return b"".join(out)

    def skip_exact(self, n: int) -> None:
        """Discard `n` bytes from stream while advancing `self.offset`."""
        rem = n
        while rem > 0:
            chunk = self.read_exact(min(1024 * 1024, rem))
            if not chunk:
                raise EOFError(f"Unexpected EOF while skipping {n} bytes at offset {self.offset}")
            rem -= len(chunk)

    def close(self) -> None:
        self._closed = True
        for fut in self._inflight.values():
            fut.cancel()
        self._inflight.clear()
        self._pool.shutdown(wait=False)


def _parse_pax_headers(payload: bytes) -> Dict[str, str]:
    """Parse POSIX.1-2001 PAX extended header lines `<length> <key>=<value>\\n`."""
    res: Dict[str, str] = {}
    pos = 0
    n = len(payload)
    while pos < n:
        sp = payload.find(b" ", pos)
        if sp == -1:
            break
        try:
            rec_len = int(payload[pos:sp].decode("ascii"))
        except ValueError:
            break
        if rec_len <= 0 or pos + rec_len > n:
            break
        rec = payload[sp + 1 : pos + rec_len]
        if rec.endswith(b"\n"):
            rec = rec[:-1]
        eq = rec.find(b"=")
        if eq != -1:
            k = rec[:eq].decode("utf-8", errors="replace")
            v = rec[eq + 1 :].decode("utf-8", errors="surrogateescape")
            res[k] = v
        pos += rec_len
    return res


def sanitize_tar_relpath(raw_name: str) -> Optional[str]:
    clean = raw_name.replace("\\", "/").lstrip("/")
    if not clean or clean == ".":
        return None
    norm = os.path.normpath(clean).replace("\\", "/")
    if norm.startswith("..") or "/../" in f"/{norm}/":
        raise ValueError(f"Unsafe path traversal in tar archive rejected: {raw_name!r}")
    return norm


def extract_one_tar_record(
    reader: ParallelRangeReader,
    dest_root: str,
    only_flac: bool = False,
) -> Tuple[bool, int, int, Optional[str], int]:
    """Read ONE complete top-level tar record (including any GNU LongName `L` / PAX `x` prefix headers).

    Returns:
      `(reached_eof, record_start_offset, record_end_offset, saved_relpath_or_None, saved_file_bytes)`
    """
    record_start = reader.offset
    gnu_longname: Optional[str] = None
    pax_overrides: Dict[str, str] = {}

    while True:
        hdr = reader.read_exact(TAR_BLOCK)
        if not hdr:
            return True, record_start, reader.offset, None, 0
        if len(hdr) < TAR_BLOCK:
            raise IOError(f"Truncated tar header ({len(hdr)} bytes) at offset {reader.offset - len(hdr)}")
        if hdr == b"\x00" * TAR_BLOCK:
            # Consume trailing zero EOF blocks cleanly
            return True, record_start, reader.offset, None, 0

        ti = tarfile.TarInfo.frombuf(hdr, encoding="utf-8", errors="surrogateescape")
        size = int(ti.size)
        pad = (TAR_BLOCK - (size % TAR_BLOCK)) % TAR_BLOCK

        # Handle GNU LongName / LongLink metadata blocks preceding the real file header
        if ti.type == tarfile.GNUTYPE_LONGNAME:
            raw = reader.read_exact(size)
            if len(raw) < size:
                raise EOFError("Unexpected EOF inside GNU LongName payload")
            if pad:
                reader.skip_exact(pad)
            gnu_longname = raw.rstrip(b"\x00").decode("utf-8", errors="surrogateescape")
            continue

        if ti.type == tarfile.GNUTYPE_LONGLINK:
            reader.skip_exact(size + pad)
            continue

        if ti.type in (tarfile.XHDTYPE, tarfile.XGLTYPE):
            raw = reader.read_exact(size)
            if len(raw) < size:
                raise EOFError("Unexpected EOF inside PAX header payload")
            if pad:
                reader.skip_exact(pad)
            if ti.type == tarfile.XHDTYPE:
                pax_overrides.update(_parse_pax_headers(raw))
            continue

        # Resolve final entry path and byte size
        name = pax_overrides.get("path") or gnu_longname or ti.name
        if "size" in pax_overrides:
            try:
                size = int(pax_overrides["size"])
                pad = (TAR_BLOCK - (size % TAR_BLOCK)) % TAR_BLOCK
            except ValueError:
                pass

        rel_path = sanitize_tar_relpath(name)

        # Skip directories or non-regular files (or non-.flac files when --only-flac is set)
        is_reg = ti.type in (tarfile.REGTYPE, tarfile.AREGTYPE)
        keep_file = bool(
            is_reg
            and rel_path is not None
            and (not only_flac or rel_path.lower().endswith(".flac"))
        )

        if not keep_file:
            if size + pad > 0:
                reader.skip_exact(size + pad)
            return False, record_start, reader.offset, None, 0

        assert rel_path is not None
        abs_dst = os.path.join(dest_root, rel_path)
        os.makedirs(os.path.dirname(abs_dst), exist_ok=True)
        tmp_dst = abs_dst + ".part"

        rem = size
        try:
            with open(tmp_dst, "wb") as wf:
                while rem > 0:
                    chunk = reader.read_exact(min(1024 * 1024, rem))
                    if not chunk:
                        raise EOFError(f"Unexpected EOF while extracting {rel_path} ({size - rem}/{size} bytes)")
                    wf.write(chunk)
                    rem -= len(chunk)
            os.replace(tmp_dst, abs_dst)
        except Exception:
            if os.path.exists(tmp_dst):
                try:
                    os.remove(tmp_dst)
                except OSError:
                    pass
            raise

        if pad:
            reader.skip_exact(pad)
        return False, record_start, reader.offset, rel_path, size


class HuaweiOBSUploader:
    """Uploads an extracted batch directory `<slot_dir>/*` into Huawei OBS and verifies 0 failures."""

    def __init__(self, args: argparse.Namespace):
        self.obs_uri = args.obs_uri.strip()
        self.backend = args.backend
        self.obsutil_bin = args.obsutil_bin.strip()
        self.upload_jobs = max(1, int(args.upload_jobs))
        self.upload_retries = max(1, int(args.upload_retries))
        self.custom_cmd = args.upload_cmd.strip()
        self.dry_run = bool(args.dry_run)

        if self.backend == "auto":
            if self.custom_cmd:
                self.backend = "custom"
            elif not self.obs_uri.startswith("obs://"):
                self.backend = "fs"
            else:
                found_bin = self._find_obsutil()
                if found_bin:
                    self.backend = "obsutil"
                    self.obsutil_bin = found_bin
                else:
                    try:
                        __import__("moxing")
                        self.backend = "moxing"
                    except ImportError:
                        try:
                            __import__("obs")
                            self.backend = "obs_sdk"
                        except ImportError:
                            raise RuntimeError(
                                "Could not auto-detect Huawei OBS upload tool (`obsutil`, `moxing`, or `esdk-obs-python`). "
                                "Please install/configure `obsutil` (or pass `--obsutil-bin /path/to/obsutil` or `--upload-cmd`)."
                            )
        elif self.backend == "obsutil" and not self.obsutil_bin:
            found_bin = self._find_obsutil()
            if not found_bin:
                raise FileNotFoundError("`obsutil` not found in PATH or `./obsutil`. Pass `--obsutil-bin /path/to/obsutil`.")
            self.obsutil_bin = found_bin

        self._obs_client = None
        if self.backend == "obs_sdk" and not self.dry_run:
            from obs import ObsClient

            ak = os.environ.get("OBS_AK") or os.environ.get("ACCESS_KEY_ID") or ""
            sk = os.environ.get("OBS_SK") or os.environ.get("SECRET_ACCESS_KEY") or ""
            ep = os.environ.get("OBS_ENDPOINT") or ""
            if not (ak and sk and ep):
                raise RuntimeError("`--backend obs_sdk` requires env vars `OBS_AK`, `OBS_SK`, and `OBS_ENDPOINT`!")
            self._obs_client = ObsClient(access_key_id=ak, secret_access_key=sk, server=ep)

    def _find_obsutil(self) -> str:
        if self.obsutil_bin and os.path.isfile(self.obsutil_bin):
            return self.obsutil_bin
        in_path = shutil.which("obsutil")
        if in_path:
            return in_path
        for cand in ("./obsutil", os.path.expanduser("~/obsutil"), "/usr/local/bin/obsutil"):
            if os.path.isfile(cand) and os.access(cand, os.X_OK):
                return cand
        return ""

    def upload_slot_dir(self, slot_dir: str) -> None:
        if self.dry_run:
            print(f"  [DRY-RUN] Would upload contents of {slot_dir} -> {self.obs_uri}", flush=True)
            return

        last_err: Optional[Exception] = None
        for attempt in range(1, self.upload_retries + 1):
            try:
                self._upload_once(slot_dir)
                return
            except Exception as e:
                last_err = e
                wait_s = min(60.0, 3.0 * (2 ** min(attempt - 1, 4)))
                print(
                    f"  [OBS-RETRY {attempt}/{self.upload_retries}] Upload failed ({e}); retrying in {wait_s:.1f}s ...",
                    flush=True,
                )
                time.sleep(wait_s)
        raise RuntimeError(f"OBS upload failed after {self.upload_retries} attempts: {last_err}")

    def _upload_once(self, slot_dir: str) -> None:
        if self.backend == "obsutil":
            dest = self.obs_uri if self.obs_uri.endswith("/") else (self.obs_uri + "/")
            cmd = [
                self.obsutil_bin,
                "cp",
                slot_dir,
                dest,
                "-r",
                "-f",
                "-flat",
                f"-j={self.upload_jobs}",
            ]
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            out = proc.stdout or ""
            if proc.returncode != 0:
                raise RuntimeError(f"obsutil exited with code {proc.returncode}:\n{out[-1200:]}")
            # Crucial Huawei obsutil safety check: ensure `Failed count` is strictly 0!
            m_fail = re.search(r"Failed count\s*(?:is)?\s*:\s*(\d+)", out, flags=re.IGNORECASE)
            if m_fail and int(m_fail.group(1)) > 0:
                raise RuntimeError(f"obsutil reported {m_fail.group(1)} failed file(s):\n{out[-1200:]}")
            return

        if self.backend == "moxing":
            import moxing as mox

            dest = self.obs_uri.rstrip("/")
            mox.file.copy_parallel(slot_dir, dest)
            return

        if self.backend == "obs_sdk":
            assert self._obs_client is not None
            if not self.obs_uri.startswith("obs://"):
                raise ValueError(f"Expected obs://bucket/prefix for obs_sdk, got {self.obs_uri}")
            rest = self.obs_uri[len("obs://") :].strip("/")
            parts = rest.split("/", 1)
            bucket = parts[0]
            prefix = parts[1] if len(parts) > 1 else ""

            files_to_put: List[Tuple[str, str]] = []
            for root, _, fnames in os.walk(slot_dir):
                for fn in fnames:
                    if fn.endswith(".part"):
                        continue
                    lp = os.path.join(root, fn)
                    rel = os.path.relpath(lp, slot_dir).replace("\\", "/")
                    key = f"{prefix}/{rel}".lstrip("/") if prefix else rel
                    files_to_put.append((lp, key))

            def _put_one(pair: Tuple[str, str]) -> None:
                lp, key = pair
                resp = self._obs_client.putFile(bucket, key, lp)
                if resp.status >= 300:
                    raise RuntimeError(f"putFile({key}) failed status={resp.status}: {resp.errorMessage}")

            with ThreadPoolExecutor(max_workers=self.upload_jobs) as pool:
                list(pool.map(_put_one, files_to_put))
            return

        if self.backend == "fs":
            os.makedirs(self.obs_uri, exist_ok=True)
            for entry in os.listdir(slot_dir):
                s_p = os.path.join(slot_dir, entry)
                d_p = os.path.join(self.obs_uri, entry)
                if os.path.isdir(s_p):
                    shutil.copytree(s_p, d_p, dirs_exist_ok=True)
                else:
                    shutil.copy2(s_p, d_p)
            return

        if self.backend == "custom":
            cmd_str = self.custom_cmd.format(batch_dir=slot_dir, obs_uri=self.obs_uri)
            proc = subprocess.run(cmd_str, shell=True)
            if proc.returncode != 0:
                raise RuntimeError(f"Custom upload command exited with code {proc.returncode}: {cmd_str}")
            return

        raise ValueError(f"Unsupported backend: {self.backend}")


def save_checkpoint_atomic(ckpt_path: str, payload: Dict[str, object]) -> None:
    tmp = ckpt_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp, ckpt_path)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Streaming Libri-Light `large.tar` Downloader -> Tar Extractor -> Huawei OBS Uploader -> Auto Cleaner"
    )
    p.add_argument("--url", type=str, default=DEFAULT_LARGE_TAR_URL, help="Remote .tar URL supporting HTTP Range")
    p.add_argument(
        "--obs-uri",
        type=str,
        required=True,
        help="Destination Huawei OBS path, e.g. `obs://my-bucket/jepa_duplex_data/libri_light/` (creates `large/...` inside)",
    )
    p.add_argument(
        "--work-dir",
        type=str,
        default="/tmp/librilight_obs_stream",
        help="Local staging directory (requires only `2 x --batch-gb` free space; checkpoint saved here unless --checkpoint-file set)",
    )
    p.add_argument(
        "--checkpoint-file",
        type=str,
        default="",
        help="Persistent JSON progress file for lossless resume (defaults to `<work-dir>/obs_stream_checkpoint.json`)",
    )
    p.add_argument(
        "--batch-gb",
        type=float,
        default=5.0,
        help="Extracted GB per upload batch (peak local disk <= 2 x batch_gb; default 5.0 GB -> <= 10 GB peak disk)",
    )
    p.add_argument(
        "--max-gb",
        type=float,
        default=0.0,
        help="0 = stream full 3,055 GB large.tar; >0 = stop cleanly after uploading N GB (useful if OBS quota < 3 TB!)",
    )
    p.add_argument("--only-flac", action="store_true", help="Extract & upload ONLY `.flac` audio files (skip `.json` metadata)")
    p.add_argument("--dl-threads", type=int, default=8, help="Parallel HTTP Range download threads in RAM (default 8)")
    p.add_argument("--chunk-mb", type=int, default=16, help="HTTP Range block size in MB per thread (default 16 MB)")
    p.add_argument("--upload-jobs", type=int, default=16, help="Concurrent file upload threads for obsutil / obs_sdk (default 16)")
    p.add_argument("--upload-retries", type=int, default=5, help="Max retries per batch upload to OBS")
    p.add_argument(
        "--backend",
        choices=["auto", "obsutil", "moxing", "obs_sdk", "fs", "custom"],
        default="auto",
        help="OBS upload backend (`auto` prefers `obsutil`, then `moxing`, then `esdk-obs-python`)",
    )
    p.add_argument("--obsutil-bin", type=str, default="", help="Explicit path to Huawei `obsutil` binary if not in PATH")
    p.add_argument("--upload-cmd", type=str, default="", help="Custom upload shell template using `{batch_dir}` and `{obs_uri}`")
    p.add_argument("--no-pipeline", action="store_true", help="Disable overlap (peak local disk drops to `1 x --batch-gb`!)")
    p.add_argument("--dry-run", action="store_true", help="Test download + extract + delete locally without uploading to OBS")
    return p


def main() -> None:
    args = build_parser().parse_args()
    work_dir = os.path.abspath(args.work_dir)
    os.makedirs(work_dir, exist_ok=True)
    ckpt_path = os.path.abspath(args.checkpoint_file.strip()) if args.checkpoint_file.strip() else os.path.join(work_dir, "obs_stream_checkpoint.json")
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)

    # Clean up any leftover unconfirmed staging slots from previous interrupted runs BEFORE starting!
    slots_root = os.path.join(work_dir, "staging_slots")
    if os.path.isdir(slots_root):
        shutil.rmtree(slots_root)
    os.makedirs(slots_root, exist_ok=True)

    confirmed_offset = 0
    total_uploaded_files = 0
    total_uploaded_bytes = 0
    completed_batches = 0
    if os.path.isfile(ckpt_path):
        with open(ckpt_path, "r", encoding="utf-8") as f:
            ck = json.load(f)
        if ck.get("url") == args.url:
            confirmed_offset = int(ck.get("confirmed_offset", 0))
            total_uploaded_files = int(ck.get("uploaded_files", 0))
            total_uploaded_bytes = int(ck.get("uploaded_bytes", 0))
            completed_batches = int(ck.get("completed_batches", 0))

    uploader = HuaweiOBSUploader(args)
    total_tar_size = probe_remote_size(args.url)

    batch_limit_bytes = max(1024 * 1024, int(round(args.batch_gb * (1024 ** 3))))
    max_upload_bytes = int(round(args.max_gb * (1024 ** 3))) if args.max_gb > 0.0 else 0
    peak_slots = 1 if args.no_pipeline else 2

    print("=" * 84)
    print(f"[LibriLight -> Huawei OBS Zero-Tar-Disk Streamer]")
    print(f"  Source URL         : {args.url} ({fmt_gb(total_tar_size)})")
    print(f"  Target OBS URI     : {args.obs_uri} (backend={uploader.backend})")
    print(f"  Resume Offset      : {confirmed_offset:,} bytes ({100.0 * confirmed_offset / max(1, total_tar_size):.2f}%)")
    print(f"  Batch Size         : {args.batch_gb:.2f} GB x {peak_slots} slot(s) => Peak Local Disk <= {args.batch_gb * peak_slots:.2f} GB")
    print(f"  Parallel Threads   : DL={args.dl_threads} x {args.chunk_mb}MB RAM | OBS Upload={args.upload_jobs}")
    if max_upload_bytes > 0:
        print(f"  Max Upload Cap     : {args.max_gb:.2f} GB")
    print(f"  Checkpoint File    : {ckpt_path}")
    print("=" * 84, flush=True)

    if confirmed_offset >= total_tar_size:
        print("[DONE] Archive already 100% streamed and confirmed in checkpoint!", flush=True)
        return
    if max_upload_bytes > 0 and total_uploaded_bytes >= max_upload_bytes:
        print(f"[DONE] Already reached `--max-gb={args.max_gb}` ({fmt_gb(total_uploaded_bytes)} uploaded)!", flush=True)
        return

    stop_event = threading.Event()
    # Queue items: Optional[Tuple[int, str, int, int, int, int]] = (batch_idx, slot_dir, start_off, end_off, n_files, n_bytes)
    q_max = 1
    upload_q: "queue.Queue[Optional[Tuple[int, str, int, int, int, int]]]" = queue.Queue(maxsize=q_max)
    free_slots_q: "queue.Queue[int]" = queue.Queue()
    for s_id in range(peak_slots):
        free_slots_q.put(s_id)

    worker_error: List[BaseException] = []
    t_global = time.perf_counter()

    def _consumer_upload_and_delete() -> None:
        nonlocal confirmed_offset, total_uploaded_files, total_uploaded_bytes, completed_batches
        try:
            while True:
                item = upload_q.get()
                if item is None:
                    upload_q.task_done()
                    break
                b_idx, slot_dir, b_start, b_end, n_files, n_bytes = item
                try:
                    t_up = time.perf_counter()
                    print(
                        f"  [Batch #{b_idx:04d} UPLOAD] {n_files:,} files ({fmt_gb(n_bytes)}) -> {args.obs_uri} ...",
                        flush=True,
                    )
                    uploader.upload_slot_dir(slot_dir)
                    up_sec = max(0.001, time.perf_counter() - t_up)

                    # Delete local extracted batch IMMEDIATELY after confirmed OBS upload!
                    shutil.rmtree(slot_dir)

                    confirmed_offset = b_end
                    total_uploaded_files += n_files
                    total_uploaded_bytes += n_bytes
                    completed_batches += 1
                    save_checkpoint_atomic(
                        ckpt_path,
                        {
                            "url": args.url,
                            "obs_uri": args.obs_uri,
                            "total_tar_size": total_tar_size,
                            "confirmed_offset": confirmed_offset,
                            "progress_pct": round(100.0 * confirmed_offset / max(1, total_tar_size), 4),
                            "uploaded_files": total_uploaded_files,
                            "uploaded_bytes": total_uploaded_bytes,
                            "uploaded_gb": round(total_uploaded_bytes / (1024 ** 3), 3),
                            "completed_batches": completed_batches,
                            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                        },
                    )
                    pct = 100.0 * confirmed_offset / max(1, total_tar_size)
                    speed_mbs = (n_bytes / (1024 * 1024)) / up_sec
                    elapsed_h = (time.perf_counter() - t_global) / 3600.0
                    print(
                        f"  [Batch #{b_idx:04d} CLEANED] OBS OK ({speed_mbs:.1f} MB/s) & local deleted | "
                        f"Total: {total_uploaded_files:,} files ({fmt_gb(total_uploaded_bytes)}, {pct:.2f}% of tar) | {elapsed_h:.2f}h",
                        flush=True,
                    )
                finally:
                    slot_num = int(os.path.basename(slot_dir).split("_")[-1])
                    free_slots_q.put(slot_num)
                    upload_q.task_done()
        except BaseException as exc:
            worker_error.append(exc)
            stop_event.set()
            # Drain slot token if blocked so producer exits promptly
            try:
                free_slots_q.put_nowait(0)
            except Exception:
                pass

    consumer_th = threading.Thread(target=_consumer_upload_and_delete, name="obs_uploader", daemon=True)
    consumer_th.start()

    reader = ParallelRangeReader(
        url=args.url,
        start_offset=confirmed_offset,
        total_size=total_tar_size,
        dl_threads=args.dl_threads,
        chunk_mb=args.chunk_mb,
        stop_event=stop_event,
    )

    batch_seq = completed_batches
    queued_plus_done_bytes = total_uploaded_bytes
    try:
        reached_eof = False
        while not reached_eof and not stop_event.is_set():
            if worker_error:
                raise worker_error[0]
            if max_upload_bytes > 0 and queued_plus_done_bytes >= max_upload_bytes:
                break

            slot_id = free_slots_q.get()
            if worker_error:
                raise worker_error[0]

            batch_seq += 1
            slot_dir = os.path.join(slots_root, f"slot_{slot_id}")
            if os.path.isdir(slot_dir):
                shutil.rmtree(slot_dir)
            os.makedirs(slot_dir, exist_ok=True)

            batch_start_off = reader.offset
            batch_end_off = batch_start_off
            batch_files = 0
            batch_bytes = 0
            t_dl = time.perf_counter()

            while batch_bytes < batch_limit_bytes:
                if stop_event.is_set():
                    break
                if max_upload_bytes > 0 and (queued_plus_done_bytes + batch_bytes) >= max_upload_bytes:
                    break
                eof, _, rec_end, rel_p, f_bytes = extract_one_tar_record(
                    reader, slot_dir, only_flac=args.only_flac
                )
                batch_end_off = rec_end
                if rel_p is not None:
                    batch_files += 1
                    batch_bytes += f_bytes
                if eof:
                    reached_eof = True
                    break

            if stop_event.is_set():
                shutil.rmtree(slot_dir, ignore_errors=True)
                break

            if batch_files == 0:
                shutil.rmtree(slot_dir, ignore_errors=True)
                if reached_eof and batch_end_off > confirmed_offset:
                    # Persist final trailing tar padding offset once previous uploads drain
                    upload_q.join()
                    if not worker_error:
                        save_checkpoint_atomic(
                            ckpt_path,
                            {
                                "url": args.url,
                                "obs_uri": args.obs_uri,
                                "total_tar_size": total_tar_size,
                                "confirmed_offset": total_tar_size,
                                "progress_pct": 100.0,
                                "uploaded_files": total_uploaded_files,
                                "uploaded_bytes": total_uploaded_bytes,
                                "uploaded_gb": round(total_uploaded_bytes / (1024 ** 3), 3),
                                "completed_batches": completed_batches,
                                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                            },
                        )
                free_slots_q.put(slot_id)
                break

            dl_sec = max(0.001, time.perf_counter() - t_dl)
            dl_mbs = (batch_bytes / (1024 * 1024)) / dl_sec
            print(
                f"[Batch #{batch_seq:04d} EXTRACTED] {batch_files:,} files ({fmt_gb(batch_bytes)}) unpacked in {dl_sec:.1f}s ({dl_mbs:.1f} MB/s)",
                flush=True,
            )
            queued_plus_done_bytes += batch_bytes
            upload_q.put((batch_seq, slot_dir, batch_start_off, batch_end_off, batch_files, batch_bytes))

        upload_q.put(None)
        consumer_th.join()
        if worker_error:
            raise worker_error[0]

    except KeyboardInterrupt:
        stop_event.set()
        print(
            f"\n[INTERRUPTED] Safely stopped! Re-run the exact same command to resume from confirmed offset "
            f"({fmt_gb(confirmed_offset)}) in {ckpt_path}.",
            flush=True,
        )
        sys.exit(130)
    finally:
        reader.close()
        shutil.rmtree(slots_root, ignore_errors=True)

    print(
        f"\n[ALL STREAMING COMPLETE] Uploaded {total_uploaded_files:,} files ({fmt_gb(total_uploaded_bytes)}) -> {args.obs_uri}\n"
        f"Local staging cleaned (`0 B` left in {slots_root}); checkpoint saved at {ckpt_path}.",
        flush=True,
    )


if __name__ == "__main__":
    main()
