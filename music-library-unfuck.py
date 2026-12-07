#!/usr/bin/env python3
"""
Automated Audio/Video Recognition, Multi-Source ID3 Tagging, Verification, and Library Organizer.

Pipeline Features:
  1. --recognize <folder> [--retry-failed]
     - Recursively scans <folder> for MP3s, non-MP3 audio (.flac, .wav, .m4a, etc.), and videos (.mp4, .mkv, etc.).
     - Converts non-MP3 audio and strips audio from videos into 320kbps MP3s via FFmpeg (collision-safe).
     - Tracks progress in <folder>/music_library.db (SQLite3) so interrupted runs resume seamlessly.
     - Enriches metadata using a 4-tier waterfall:
         1) Shazamio (audio fingerprint, baseline tags, lyrics, cover art)
         2) iTunes Search API (high-res 1000x1000 cover art, album, release year, genre, track/total)
         3) MusicBrainz API (ISRC, record label, composer, album artist)
         4) Deezer Public API (final failsafe for cover art, album, album artist, year, track #, ISRC)
     - Computes post-tag SHA-256 checksums and verifies full database/filesystem integrity.

  2. --status <folder>
     - Displays indexing & completion counts, failed track errors, tracks missing core fields
       (Track Name, Artist, Album, or Album Art), and overall VALID/INVALID status.

  3. --reorganize <folder>
     - Requires a verified VALID database.
     - Copies and organizes tracks into a sibling staging folder (<folder>.tmp_reorg) using:
       <folder>.tmp_reorg / Album Artist / [Year] Album / 01 - Track Title.mp3
     - Verifies SHA-256 checksums on every staged file before prompting for explicit "YES" confirmation.
     - Atomically renames <folder> -> <folder>.old and <folder>.tmp_reorg -> <folder>.
"""

import argparse
import asyncio
import hashlib
import os
import re
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import aiohttp
import musicbrainzngs
from mutagen.id3 import (
    APIC,
    ID3,
    ID3NoHeaderError,
    TALB,
    TCOM,
    TCON,
    TDRC,
    TPE1,
    TPE2,
    TPUB,
    TRCK,
    TSRC,
    TIT2,
    USLT,
)
from shazamio import Shazam

# Configure MusicBrainz User-Agent (Required by MusicBrainz API guidelines)
musicbrainzngs.set_useragent("AutoMusicTagger", "1.2", "contact@example.com")

AUDIO_EXTENSIONS = {
    ".flac",
    ".wav",
    ".m4a",
    ".aac",
    ".ogg",
    ".wma",
    ".opus",
    ".aiff",
    ".alac",
}
VIDEO_EXTENSIONS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv", ".wmv", ".m4v"}
DB_FILENAME = "music_library.db"


# ==============================================================================
# 1. DATABASE & CHECKSUM UTILITIES
# ==============================================================================
def get_db_path(root_dir: Path) -> Path:
    return root_dir / DB_FILENAME


def init_db(root_dir: Path) -> sqlite3.Connection:
    """Initializes or connects to the SQLite database inside the target folder."""
    db_path = get_db_path(root_dir)
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS tracks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            original_path TEXT UNIQUE,
            current_path TEXT UNIQUE,
            status TEXT NOT NULL, -- 'PENDING', 'TAGGED', 'FAILED', 'ORGANIZED'
            error_msg TEXT,
            sha256 TEXT,
            title TEXT,
            artist TEXT,
            album_artist TEXT,
            album TEXT,
            year TEXT,
            genre TEXT,
            track_num TEXT,
            isrc TEXT,
            label TEXT,
            composer TEXT,
            has_cover INTEGER DEFAULT 0
        )
    """)
    conn.commit()
    return conn


def compute_sha256(file_path: Path) -> str:
    """Computes SHA-256 checksum for file integrity verification."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


# ==============================================================================
# 2. FFMPEG CONVERSION & QUEUE DISCOVERY
# ==============================================================================
def check_ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def convert_to_mp3(input_path: Path) -> Optional[Path]:
    """Converts non-MP3 audio or strips video to a 320kbps MP3 without overwriting existing MP3s."""
    output_path = input_path.with_suffix(".mp3")
    if output_path.exists():
        # Collision-safe naming if an unrelated .mp3 with the same stem already exists
        output_path = input_path.with_name(f"{input_path.stem}_converted.mp3")
        counter = 1
        while output_path.exists():
            output_path = input_path.with_name(
                f"{input_path.stem}_converted_{counter}.mp3"
            )
            counter += 1

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-vn",
        "-acodec",
        "libmp3lame",
        "-ab",
        "320k",
        "-ar",
        "44100",
        "-loglevel",
        "error",
        str(output_path),
    ]
    try:
        subprocess.run(cmd, check=True)
        input_path.unlink()
        print(
            f"[FFmpeg] Converted & removed source: {input_path.name} -> {output_path.name}"
        )
        return output_path
    except subprocess.CalledProcessError as e:
        print(f"[FFmpeg Error] Failed to convert {input_path.name}: {e}")
        return None


def scan_and_queue_files(
    root_dir: Path, conn: sqlite3.Connection, retry_failed: bool = False
) -> int:
    """Recursively scans folder, converts media to MP3, and registers new files in SQLite."""
    cursor = conn.cursor()

    if retry_failed:
        cursor.execute(
            "UPDATE tracks SET status = 'PENDING', error_msg = NULL WHERE status = 'FAILED'"
        )
        reset_count = cursor.rowcount
        if reset_count:
            print(f"[Queue] Reset {reset_count} previously FAILED tracks to PENDING.")
        conn.commit()

    all_files = [
        p for p in root_dir.rglob("*") if p.is_file() and p.name != DB_FILENAME
    ]
    needs_ffmpeg = any(
        p.suffix.lower() in AUDIO_EXTENSIONS or p.suffix.lower() in VIDEO_EXTENSIONS
        for p in all_files
    )

    if needs_ffmpeg and not check_ffmpeg_available():
        raise RuntimeError(
            "Non-MP3 audio or video files were found, but 'ffmpeg' is not installed or not in PATH."
        )

    newly_queued = 0
    for file_path in all_files:
        if not file_path.exists():
            continue

        ext = file_path.suffix.lower()
        mp3_path: Optional[Path] = None

        if ext in AUDIO_EXTENSIONS or ext in VIDEO_EXTENSIONS:
            mp3_path = convert_to_mp3(file_path)
        elif ext == ".mp3":
            mp3_path = file_path

        if mp3_path and mp3_path.exists():
            rel_path = mp3_path.relative_to(root_dir).as_posix()
            cursor.execute(
                "SELECT id FROM tracks WHERE current_path = ? OR original_path = ?",
                (rel_path, rel_path),
            )
            if cursor.fetchone() is None:
                cursor.execute(
                    """
                    INSERT INTO tracks (original_path, current_path, status)
                    VALUES (?, ?, 'PENDING')
                    """,
                    (rel_path, rel_path),
                )
                newly_queued += 1

    conn.commit()
    return newly_queued


# ==============================================================================
# 3. MULTI-SOURCE METADATA WATERFALL (iTunes -> MusicBrainz -> Deezer)
# ==============================================================================
async def fetch_itunes_fallback(
    session: aiohttp.ClientSession, artist: str, title: str
) -> Dict[str, Any]:
    """Tier 2 Fallback: Queries public iTunes Search API for cover art, album, year, genre, track #."""
    if not (artist or title):
        return {}
    url = "https://itunes.apple.com/search"
    params = {
        "term": f"{artist} {title}".strip(),
        "media": "music",
        "entity": "song",
        "limit": 1,
    }
    try:
        async with session.get(url, params=params, timeout=session.timeout) as resp:
            if resp.status == 200:
                data = await resp.json(content_type=None)
                results = data.get("results", [])
                if results:
                    item = results[0]
                    art_url = item.get("artworkUrl100", "").replace(
                        "100x100bb", "1000x1000bb"
                    )
                    t_num = str(item.get("trackNumber", "") or "")
                    t_tot = str(item.get("trackCount", "") or "")
                    return {
                        "album": item.get("collectionName", "") or "",
                        "album_artist": item.get("artistName", "") or "",
                        "year": (item.get("releaseDate", "") or "")[:4],
                        "genre": item.get("primaryGenreName", "") or "",
                        "track_num": f"{t_num}/{t_tot}" if t_num and t_tot else t_num,
                        "cover_url": art_url,
                    }
    except Exception as e:
        print(f"  [iTunes Warning] {e}")
    return {}


def _sync_musicbrainz_lookup(artist: str, title: str, isrc: str = "") -> Dict[str, Any]:
    """Tier 3 Fallback (Synchronous): Queries MusicBrainz for ISRC, Label, Composer, Album Artist."""
    result_data: Dict[str, Any] = {}
    try:
        recording = None
        if isrc:
            res = musicbrainzngs.get_recordings_by_isrc(
                isrc, includes=["artists", "releases"]
            )
            recordings = res.get("isrc", {}).get("recording-list", [])
            if recordings:
                recording = recordings[0]

        if not recording and artist and title:
            res = musicbrainzngs.search_recordings(
                artist=artist, recording=title, limit=1
            )
            recordings = res.get("recording-list", [])
            if recordings:
                recording = recordings[0]

        if recording:
            rec_id = recording.get("id")
            full_rec = musicbrainzngs.get_recording_by_id(
                rec_id, includes=["artists", "releases", "work-rels", "isrcs"]
            ).get("recording", {})

            isrcs = full_rec.get("isrc-list", [])
            if isrcs:
                result_data["isrc"] = isrcs[0]

            releases = full_rec.get("release-list", [])
            if releases:
                rel = releases[0]
                result_data["album"] = rel.get("title", "") or ""
                result_data["year"] = (rel.get("date", "") or "")[:4]
                rel_id = rel.get("id")
                if rel_id:
                    rel_info = musicbrainzngs.get_release_by_id(
                        rel_id, includes=["labels", "artist-credits"]
                    ).get("release", {})
                    label_info = rel_info.get("label-info-list", [])
                    if label_info and "label" in label_info[0]:
                        result_data["label"] = (
                            label_info[0]["label"].get("name", "") or ""
                        )
                    artist_credit = rel_info.get("artist-credit-phrase", "")
                    if artist_credit:
                        result_data["album_artist"] = artist_credit

            for rel in full_rec.get("work-relation-list", []):
                work_id = rel.get("work", {}).get("id")
                if work_id:
                    work = musicbrainzngs.get_work_by_id(
                        work_id, includes=["artist-rels"]
                    ).get("work", {})
                    for a_rel in work.get("artist-relation-list", []):
                        if a_rel.get("type") == "composer":
                            result_data["composer"] = (
                                a_rel.get("artist", {}).get("name", "") or ""
                            )
                            break
    except Exception as e:
        print(f"  [MusicBrainz Warning] {e}")
    return result_data


async def fetch_musicbrainz_fallback(
    artist: str, title: str, isrc: str = ""
) -> Dict[str, Any]:
    """Runs MusicBrainz query in a thread pool and respects the 1 req/sec rate limit."""
    data = await asyncio.to_thread(_sync_musicbrainz_lookup, artist, title, isrc)
    await asyncio.sleep(1.1)
    return data


async def fetch_deezer_fallback(
    session: aiohttp.ClientSession, artist: str, title: str
) -> Dict[str, Any]:
    """Tier 4 Final Failsafe: Queries Deezer's public API for missing cover art, album, year, ISRC."""
    if not (artist or title):
        return {}
    search_url = "https://api.deezer.com/search"
    query = (
        f'artist:"{artist}" track:"{title}"'
        if (artist and title)
        else f"{artist} {title}".strip()
    )
    try:
        async with session.get(
            search_url, params={"q": query, "limit": 1}, timeout=session.timeout
        ) as resp:
            if resp.status == 200:
                data = await resp.json(content_type=None)
                items = data.get("data", [])
                if not items and artist and title:
                    # Retry with looser plain query if strict field search returned nothing
                    async with session.get(
                        search_url,
                        params={"q": f"{artist} {title}", "limit": 1},
                        timeout=session.timeout,
                    ) as resp2:
                        if resp2.status == 200:
                            data2 = await resp2.json(content_type=None)
                            items = data2.get("data", [])

                if items:
                    track_item = items[0]
                    album_obj = track_item.get("album", {}) or {}
                    artist_obj = track_item.get("artist", {}) or {}
                    cover_url = (
                        album_obj.get("cover_xl")
                        or album_obj.get("cover_big")
                        or album_obj.get("cover_medium")
                        or ""
                    )
                    result: Dict[str, Any] = {
                        "album": album_obj.get("title", "") or "",
                        "album_artist": artist_obj.get("name", "") or "",
                        "cover_url": cover_url,
                    }

                    # Fetch full Deezer track object for ISRC, track_position, and release_date
                    track_id = track_item.get("id")
                    if track_id:
                        async with session.get(
                            f"https://api.deezer.com/track/{track_id}",
                            timeout=session.timeout,
                        ) as t_resp:
                            if t_resp.status == 200:
                                t_data = await t_resp.json(content_type=None)
                                if t_data.get("isrc"):
                                    result["isrc"] = t_data["isrc"]
                                if t_data.get("track_position"):
                                    result["track_num"] = str(t_data["track_position"])
                                rel_date = t_data.get("release_date", "") or ""
                                if len(rel_date) >= 4:
                                    result["year"] = rel_date[:4]
                    return result
    except Exception as e:
        print(f"  [Deezer Warning] {e}")
    return {}


# ==============================================================================
# 4. TRACK RECOGNITION & ID3 TAGGING
# ==============================================================================
async def tag_single_track(
    shazam: Shazam, session: aiohttp.ClientSession, file_path: Path
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Identifies track via Shazam, enriches through 3 fallback APIs, and writes ID3v2.3 tags."""
    try:
        out = await shazam.recognize(str(file_path))
    except Exception as e:
        return None, f"Shazam API error: {e}"

    track = out.get("track")
    if not track:
        return None, "No Shazam match found"

    meta: Dict[str, Any] = {
        "title": (track.get("title") or "").strip(),
        "artist": (track.get("subtitle") or "").strip(),
        "album_artist": "",
        "album": "",
        "year": "",
        "genre": (track.get("genres", {}).get("primary") or "").strip(),
        "track_num": "",
        "isrc": (track.get("isrc") or "").strip(),
        "label": "",
        "composer": "",
        "lyrics": "",
        "cover_url": track.get("images", {}).get("coverarthq")
        or track.get("images", {}).get("coverart")
        or "",
        "has_cover": 0,
    }

    for section in track.get("sections", []):
        if section.get("type") == "SONG":
            for item in section.get("metadata", []):
                m_title = item.get("title")
                if m_title == "Album":
                    meta["album"] = (item.get("text") or "").strip()
                elif m_title == "Released":
                    meta["year"] = (item.get("text") or "").strip()
                elif m_title == "Label":
                    meta["label"] = (item.get("text") or "").strip()
        elif section.get("type") == "LYRICS":
            meta["lyrics"] = "".join(section.get("text", []))

    if not meta["title"] or not meta["artist"]:
        return None, "Incomplete Shazam match (missing title or artist)"

    # Tier 2: iTunes Search API
    if not all(
        [
            meta["cover_url"],
            meta["album"],
            meta["year"],
            meta["track_num"],
            meta["genre"],
        ]
    ):
        itunes_data = await fetch_itunes_fallback(
            session, meta["artist"], meta["title"]
        )
        for k, v in itunes_data.items():
            if not meta.get(k) and v:
                meta[k] = v

    # Tier 3: MusicBrainz API
    if not all(
        [
            meta["isrc"],
            meta["label"],
            meta["composer"],
            meta["album_artist"],
            meta["album"],
        ]
    ):
        mb_data = await fetch_musicbrainz_fallback(
            meta["artist"], meta["title"], meta["isrc"]
        )
        for k, v in mb_data.items():
            if not meta.get(k) and v:
                meta[k] = v

    # Tier 4: Deezer Public API (Final Failsafe)
    if not all(
        [
            meta["cover_url"],
            meta["album"],
            meta["album_artist"],
            meta["year"],
            meta["isrc"],
        ]
    ):
        deezer_data = await fetch_deezer_fallback(
            session, meta["artist"], meta["title"]
        )
        for k, v in deezer_data.items():
            if not meta.get(k) and v:
                meta[k] = v

    meta["album_artist"] = meta["album_artist"] or meta["artist"]

    # Write ID3v2.3 Tags
    try:
        tags = ID3(str(file_path))
    except ID3NoHeaderError:
        tags = ID3()

    if meta["title"]:
        tags["TIT2"] = TIT2(encoding=3, text=meta["title"])
    if meta["artist"]:
        tags["TPE1"] = TPE1(encoding=3, text=meta["artist"])
    if meta["album_artist"]:
        tags["TPE2"] = TPE2(encoding=3, text=meta["album_artist"])
    if meta["album"]:
        tags["TALB"] = TALB(encoding=3, text=meta["album"])
    if meta["genre"]:
        tags["TCON"] = TCON(encoding=3, text=meta["genre"])
    if meta["year"]:
        tags["TDRC"] = TDRC(encoding=3, text=meta["year"])
    if meta["track_num"]:
        tags["TRCK"] = TRCK(encoding=3, text=meta["track_num"])
    if meta["isrc"]:
        tags["TSRC"] = TSRC(encoding=3, text=meta["isrc"])
    if meta["label"]:
        tags["TPUB"] = TPUB(encoding=3, text=meta["label"])
    if meta["composer"]:
        tags["TCOM"] = TCOM(encoding=3, text=meta["composer"])
    if meta["lyrics"]:
        tags["USLT::eng"] = USLT(encoding=3, lang="eng", desc="", text=meta["lyrics"])

    # Download & Embed Cover Art
    if meta["cover_url"]:
        candidates = [meta["cover_url"]]
        if "1000x1000bb" in meta["cover_url"]:
            candidates.append(meta["cover_url"].replace("1000x1000bb", "600x600bb"))

        for candidate in candidates:
            try:
                async with session.get(candidate, timeout=session.timeout) as resp:
                    if resp.status == 200:
                        img_data = await resp.read()
                        if img_data:
                            tags["APIC"] = APIC(
                                encoding=3,
                                mime=resp.headers.get("Content-Type", "image/jpeg"),
                                type=3,
                                desc="Cover",
                                data=img_data,
                            )
                            meta["has_cover"] = 1
                            break
            except Exception:
                continue

    try:
        tags.save(str(file_path), v2_version=3)
    except Exception as e:
        return None, f"Mutagen ID3 save error: {e}"

    meta["sha256"] = compute_sha256(file_path)
    return meta, None


# ==============================================================================
# 5. DATABASE VERIFICATION & STATUS AUDIT
# ==============================================================================
def verify_database_integrity(
    root_dir: Path, conn: sqlite3.Connection
) -> Tuple[bool, List[str]]:
    """
    Verifies that:
      1) Zero tracks are PENDING or FAILED.
      2) Every track in DB exists on disk, has title & artist, and matches its stored SHA-256.
      3) Every file on disk (excluding music_library.db) is accounted for in DB.
    """
    issues: List[str] = []
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*) FROM tracks")
    total_rows = cursor.fetchone()[0]
    if total_rows == 0:
        issues.append("Database contains 0 indexed tracks.")
        return False, issues

    cursor.execute("SELECT COUNT(*) FROM tracks WHERE status = 'PENDING'")
    pending_count = cursor.fetchone()[0]
    if pending_count > 0:
        issues.append(f"{pending_count} track(s) are still PENDING recognition.")

    cursor.execute("SELECT COUNT(*) FROM tracks WHERE status = 'FAILED'")
    failed_count = cursor.fetchone()[0]
    if failed_count > 0:
        issues.append(f"{failed_count} track(s) FAILED recognition.")

    cursor.execute("SELECT current_path, status, title, artist, sha256 FROM tracks")
    db_paths = set()
    for rel_path, status, title, artist, stored_hash in cursor.fetchall():
        db_paths.add(rel_path)
        full_path = root_dir / rel_path
        if not full_path.exists():
            issues.append(f"Indexed file missing from disk: {rel_path}")
            continue
        if status in ("TAGGED", "ORGANIZED"):
            if not title or not artist:
                issues.append(f"Missing core tags (title/artist) in DB for: {rel_path}")
            if not stored_hash:
                issues.append(f"Missing SHA-256 hash in DB for: {rel_path}")
            elif compute_sha256(full_path) != stored_hash:
                issues.append(f"SHA-256 checksum mismatch on disk for: {rel_path}")

    disk_files = {
        p.relative_to(root_dir).as_posix()
        for p in root_dir.rglob("*")
        if p.is_file() and p.name != DB_FILENAME
    }
    untracked = disk_files - db_paths
    if untracked:
        issues.append(
            f"{len(untracked)} file(s) on disk are not indexed in the database."
        )

    return len(issues) == 0, issues


def cmd_status(folder_str: str) -> int:
    """Implements --status <folder>: reports completion numbers and missing metadata/art."""
    root_dir = Path(folder_str).resolve()
    if not root_dir.is_dir():
        print(f"Error: Folder does not exist: {root_dir}")
        return 1

    db_path = get_db_path(root_dir)
    if not db_path.exists():
        print(f"Status for: {root_dir}")
        print(f'No database ({DB_FILENAME}) found. Run --recognize "{root_dir}" first.')
        return 1

    conn = sqlite3.connect(db_path)
    try:
        cursor = conn.cursor()

        # Disk counts
        all_disk_files = [
            p for p in root_dir.rglob("*") if p.is_file() and p.name != DB_FILENAME
        ]
        mp3_on_disk = sum(1 for p in all_disk_files if p.suffix.lower() == ".mp3")
        unconverted_on_disk = sum(
            1
            for p in all_disk_files
            if p.suffix.lower() in (AUDIO_EXTENSIONS | VIDEO_EXTENSIONS)
        )

        # DB counts
        cursor.execute("SELECT status, COUNT(*) FROM tracks GROUP BY status")
        status_counts = dict(cursor.fetchall())
        tagged_count = status_counts.get("TAGGED", 0)
        organized_count = status_counts.get("ORGANIZED", 0)
        pending_count = status_counts.get("PENDING", 0)
        failed_count = status_counts.get("FAILED", 0)
        total_indexed = sum(status_counts.values())
        completed_total = tagged_count + organized_count
        pct = (completed_total / total_indexed * 100.0) if total_indexed > 0 else 0.0

        print("=" * 64)
        print(f"LIBRARY STATUS: {root_dir}")
        print("=" * 64)
        print(
            f"Files on Disk          : {len(all_disk_files)} total ({mp3_on_disk} MP3, {unconverted_on_disk} unconverted)"
        )
        print(f"Indexed in Database    : {total_indexed}")
        print(
            f"Completely Tagged      : {completed_total} / {total_indexed} ({pct:.1f}%)"
        )
        print(f"  - Tagged (Unsorted)  : {tagged_count}")
        print(f"  - Organized (Sorted) : {organized_count}")
        print(f"  - Pending            : {pending_count}")
        print(f"  - Failed             : {failed_count}")

        # List failed tracks if any
        if failed_count > 0:
            print("--- FAILED TRACKS ---")
            cursor.execute(
                "SELECT current_path, error_msg FROM tracks WHERE status = 'FAILED'"
            )
            for rel_path, err in cursor.fetchall():
                print(f"  [FAILED] {rel_path} -> {err or 'Unknown error'}")

        # Audit missing core fields (Track Name, Artist, Album, Album Art) among tagged/organized tracks
        cursor.execute("""
            SELECT current_path, title, artist, album, has_cover
            FROM tracks
            WHERE status IN ('TAGGED', 'ORGANIZED')
              AND (
                  title IS NULL OR TRIM(title) = '' OR
                  artist IS NULL OR TRIM(artist) = '' OR
                  album IS NULL OR TRIM(album) = '' OR
                  has_cover = 0
              )
        """)
        incomplete_rows = cursor.fetchall()

        print("--- MISSING METADATA / ALBUM ART AUDIT ---")
        if not incomplete_rows:
            print("  All tagged tracks have Track Name, Artist, Album, and Album Art!")
        else:
            print(f"  {len(incomplete_rows)} track(s) are missing one or more fields:")
            for rel_path, title, artist, album, has_cover in incomplete_rows:
                missing = []
                if not title or not title.strip():
                    missing.append("Track Name")
                if not artist or not artist.strip():
                    missing.append("Artist")
                if not album or not album.strip():
                    missing.append("Album")
                if not has_cover:
                    missing.append("Album Art")
                print(f"  - {rel_path} | Missing: {', '.join(missing)}")

        is_valid, issues = verify_database_integrity(root_dir, conn)
        print("--- VERIFICATION VERDICT ---")
        if is_valid:
            print("  RESULT: VALID (Ready for --reorganize)")
            return 0
        else:
            print("  RESULT: INVALID")
            for issue in issues:
                print(f"    * {issue}")
            return 1
    finally:
        conn.close()


# ==============================================================================
# 6. CLI COMMAND: --recognize
# ==============================================================================
async def cmd_recognize(folder_str: str, retry_failed: bool = False) -> int:
    root_dir = Path(folder_str).resolve()
    if not root_dir.is_dir():
        print(f"Error: Folder does not exist: {root_dir}")
        return 1

    db_existed = get_db_path(root_dir).exists()
    conn = init_db(root_dir)
    try:
        if db_existed:
            print(
                f"[DB] Found existing database at {get_db_path(root_dir)}. Resuming..."
            )
        else:
            print(f"[DB] Created new database at {get_db_path(root_dir)}.")

        newly_queued = scan_and_queue_files(root_dir, conn, retry_failed=retry_failed)
        if newly_queued:
            print(f"[Queue] Added {newly_queued} new MP3 track(s) to queue.")

        cursor = conn.cursor()
        cursor.execute("SELECT id, current_path FROM tracks WHERE status = 'PENDING'")
        pending = cursor.fetchall()

        if pending:
            print(f"[Tagging] Processing {len(pending)} PENDING track(s)...")
            shazam = Shazam()
            async with aiohttp.ClientSession() as session:
                for idx, (row_id, rel_path) in enumerate(pending, start=1):
                    full_path = root_dir / rel_path
                    if not full_path.exists():
                        cursor.execute(
                            "UPDATE tracks SET status = 'FAILED', error_msg = 'File missing before tagging' WHERE id = ?",
                            (row_id,),
                        )
                        conn.commit()
                        continue

                    print(f"[{idx}/{len(pending)}] Recognizing: {rel_path}")
                    meta, err_msg = await tag_single_track(shazam, session, full_path)

                    if meta:
                        cursor.execute(
                            """
                            UPDATE tracks SET
                                status = 'TAGGED',
                                error_msg = NULL,
                                sha256 = ?,
                                title = ?,
                                artist = ?,
                                album_artist = ?,
                                album = ?,
                                year = ?,
                                genre = ?,
                                track_num = ?,
                                isrc = ?,
                                label = ?,
                                composer = ?,
                                has_cover = ?
                            WHERE id = ?
                            """,
                            (
                                meta["sha256"],
                                meta["title"],
                                meta["artist"],
                                meta["album_artist"],
                                meta["album"],
                                meta["year"],
                                meta["genre"],
                                meta["track_num"],
                                meta["isrc"],
                                meta["label"],
                                meta["composer"],
                                meta["has_cover"],
                                row_id,
                            ),
                        )
                        art_tag = "Yes" if meta["has_cover"] else "No"
                        print(
                            f"  -> Tagged: {meta['artist']} - {meta['title']} | "
                            f"Album: {meta['album'] or 'N/A'} | Art: {art_tag}"
                        )
                    else:
                        cursor.execute(
                            "UPDATE tracks SET status = 'FAILED', error_msg = ? WHERE id = ?",
                            (err_msg, row_id),
                        )
                        print(f"  -> Failed: {err_msg}")

                    conn.commit()
                    await asyncio.sleep(2.2)  # Polite rate-limit delay for Shazam
        else:
            print("[Tagging] No PENDING tracks in queue.")

        is_valid, issues = verify_database_integrity(root_dir, conn)
        if is_valid:
            print("RESULT: VALID")
            return 0
        else:
            print("RESULT: INVALID")
            for issue in issues:
                print(f"  - {issue}")
            return 1
    finally:
        conn.close()


# ==============================================================================
# 7. CLI COMMAND: --reorganize
# ==============================================================================
def sanitize_path_component(name: str) -> str:
    """Strips filesystem-unsafe characters and trailing dots/spaces."""
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).rstrip(". ")
    return cleaned or "Unknown"


def cmd_reorganize(folder_str: str) -> int:
    root_dir = Path(folder_str).resolve()
    if not root_dir.is_dir():
        print(f"Error: Folder does not exist: {root_dir}")
        return 1

    db_path = get_db_path(root_dir)
    if not db_path.exists():
        print(f"Error: No {DB_FILENAME} found in {root_dir}. Run --recognize first.")
        return 1

    conn = sqlite3.connect(db_path)
    try:
        is_valid, issues = verify_database_integrity(root_dir, conn)
        if not is_valid:
            print("Aborting --reorganize: Folder database is NOT verified VALID.")
            for issue in issues:
                print(f"  - {issue}")
            return 1

        parent_dir = root_dir.parent
        tmp_dir = parent_dir / f"{root_dir.name}.tmp_reorg"
        old_dir = parent_dir / f"{root_dir.name}.old"

        if old_dir.exists():
            print(f"Error: Backup folder already exists at '{old_dir}'.")
            print(
                "Please remove or move the existing .old folder before reorganizing again."
            )
            return 1

        if tmp_dir.exists():
            print(f"[Cleanup] Removing leftover temporary staging folder: {tmp_dir}")
            shutil.rmtree(tmp_dir)

        print(f"[Stage] Creating sibling temporary directory: {tmp_dir}")
        tmp_dir.mkdir(parents=True, exist_ok=False)

        # Copy database into staged directory and update paths there
        tmp_db_path = get_db_path(tmp_dir)
        shutil.copy2(db_path, tmp_db_path)

        tmp_conn = sqlite3.connect(tmp_db_path)
        try:
            cursor = tmp_conn.cursor()
            cursor.execute("""
                SELECT id, current_path, sha256, title, artist, album_artist, album, year, track_num
                FROM tracks
            """)
            rows = cursor.fetchall()

            print(
                f"[Stage] Copying and verifying {len(rows)} track(s) into Artist/Album hierarchy..."
            )
            for (
                row_id,
                rel_path,
                expected_hash,
                title,
                artist,
                album_artist,
                album,
                year,
                track_num,
            ) in rows:
                src_file = root_dir / rel_path
                safe_artist = sanitize_path_component(
                    album_artist or artist or "Unknown Artist"
                )
                safe_album = sanitize_path_component(album or "Singles")
                album_folder = f"[{year}] {safe_album}" if year else safe_album
                safe_title = sanitize_path_component(title or src_file.stem)

                track_prefix = ""
                if track_num:
                    first_num = track_num.split("/")[0].strip()
                    if first_num.isdigit():
                        track_prefix = f"{int(first_num):02d} - "

                dest_folder = tmp_dir / safe_artist / album_folder
                dest_folder.mkdir(parents=True, exist_ok=True)
                dest_file = dest_folder / f"{track_prefix}{safe_title}.mp3"

                counter = 1
                while dest_file.exists():
                    dest_file = (
                        dest_folder / f"{track_prefix}{safe_title} ({counter}).mp3"
                    )
                    counter += 1

                shutil.copy2(src_file, dest_file)

                # Verify SHA-256 checksum on copied file
                actual_hash = compute_sha256(dest_file)
                if actual_hash != expected_hash:
                    raise RuntimeError(
                        f"Checksum mismatch after copying {rel_path} -> {dest_file}"
                    )

                new_rel_path = dest_file.relative_to(tmp_dir).as_posix()
                cursor.execute(
                    "UPDATE tracks SET current_path = ?, status = 'ORGANIZED' WHERE id = ?",
                    (new_rel_path, row_id),
                )

            tmp_conn.commit()

            # Verify staged directory integrity completely before asking user
            staged_valid, staged_issues = verify_database_integrity(tmp_dir, tmp_conn)
            if not staged_valid:
                raise RuntimeError(
                    f"Staged folder verification failed: {staged_issues}"
                )

        finally:
            tmp_conn.close()

        conn.close()

        print("" + "=" * 64)
        print("STAGING COMPLETE & VERIFIED (ALL SHA-256 CHECKSUMS MATCH)")
        print("=" * 64)
        print(f"Original folder : {root_dir}")
        print(f"Backup target   : {old_dir}")
        print(f"Staged library  : {tmp_dir}")
        print("Confirming will:")
        print(f"  1. Rename '{root_dir.name}' -> '{old_dir.name}'")
        print(f"  2. Rename '{tmp_dir.name}' -> '{root_dir.name}'")
        print("  (You will be responsible for deleting the .old folder afterward.)")

        answer = input("Type YES to swap folders now (anything else aborts): ").strip()
        if answer != "YES":
            print("Aborted by user. Cleaning up temporary staging folder...")
            shutil.rmtree(tmp_dir, ignore_errors=True)
            print("Original folder was NOT modified.")
            return 1

        # Atomic directory swap on the same filesystem
        root_dir.rename(old_dir)
        try:
            tmp_dir.rename(root_dir)
        except Exception as swap_err:
            # Rollback original folder name if second rename fails
            old_dir.rename(root_dir)
            raise RuntimeError(f"Swap failed and rolled back: {swap_err}")

        print("SUCCESS! Library reorganized cleanly.")
        print(f"Active library : {root_dir}")
        print(f"Backup folder  : {old_dir} (safe to delete manually once verified)")
        return 0

    except Exception as e:
        print(f"[Reorganize Error] {e}")
        tmp_dir_cleanup = root_dir.parent / f"{root_dir.name}.tmp_reorg"
        if tmp_dir_cleanup.exists():
            shutil.rmtree(tmp_dir_cleanup, ignore_errors=True)
        return 1
    finally:
        try:
            conn.close()
        except Exception:
            pass


# ==============================================================================
# 8. ARGUMENT PARSER ENTRYPOINT
# ==============================================================================
def main() -> int:
    parser = argparse.ArgumentParser(
        description="Shazamio + iTunes + MusicBrainz + Deezer Audio Tagger & Library Organizer"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--recognize",
        metavar="FOLDER",
        help="Convert media to MP3, recognize/tag tracks, and verify SQLite database.",
    )
    group.add_argument(
        "--status",
        metavar="FOLDER",
        help="Display indexing counts and audit tracks missing title, artist, album, or cover art.",
    )
    group.add_argument(
        "--reorganize",
        metavar="FOLDER",
        help="Reorganize a verified folder into Artist/[Year] Album via safe temp staging.",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="When used with --recognize, resets previously FAILED tracks to PENDING and retries them.",
    )

    args = parser.parse_args()

    if args.recognize:
        return asyncio.run(
            cmd_recognize(args.recognize, retry_failed=args.retry_failed)
        )
    elif args.status:
        return cmd_status(args.status)
    elif args.reorganize:
        return cmd_reorganize(args.reorganize)
    return 0


if __name__ == "__main__":
    rv = main()
    sys.exit(rv)
