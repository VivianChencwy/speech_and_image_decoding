"""Extract every *complete* member of a truncated zip by walking local file headers (no central directory needed).
Each member is CRC-checked; a member cut by the truncation is skipped. Handles zip64 extra fields, stored/deflate.
Usage: python speechdec/b2v/salvage_zip.py <zip> <out_dir>
"""
import os
import struct
import sys
import zlib

ZIP, OUT = sys.argv[1], sys.argv[2]
total = os.path.getsize(ZIP)
f = open(ZIP, "rb")
ok = bad = 0
while True:
    pos = f.tell()
    h = f.read(30)
    if len(h) < 30 or h[:4] != b"PK\x03\x04":
        break
    _, _, flag, meth, _, _, crc, cs, us, nl, el = struct.unpack("<IHHHHHIIIHH", h)
    name = f.read(nl).decode("utf-8", "replace"); extra = f.read(el)
    j = 0
    while j + 4 <= len(extra):
        hid, sz = struct.unpack("<HH", extra[j:j + 4])
        if hid == 1:
            vals = list(struct.unpack("<" + "Q" * (sz // 8), extra[j + 4:j + 4 + sz]))
            if us == 0xFFFFFFFF: us = vals.pop(0)
            if cs == 0xFFFFFFFF: cs = vals.pop(0)
        j += 4 + sz
    start = f.tell()
    if flag & 8:                       # sizes follow the data: stream-decompress until the deflate stream ends
        if name.endswith("/") and meth == 0:
            pass
        elif meth != 8:
            print("stored member with data descriptor, cannot walk:", name); break
        else:
            dst = os.path.join(OUT, name)
            if not os.path.abspath(dst).startswith(os.path.abspath(OUT)):
                raise SystemExit("unsafe path " + name)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            dec = zlib.decompressobj(-15); c = 0; n_in = 0
            with open(dst + ".part", "wb") as o:
                while not dec.eof:
                    b = f.read(1 << 24)
                    if not b:
                        break
                    n_in += len(b)
                    out = dec.decompress(b); c = zlib.crc32(out, c); o.write(out)
            if not dec.eof:
                os.remove(dst + ".part"); print(f"TRUNCATED {name}"); bad += 1; break
            f.seek(start + n_in - len(dec.unused_data))
            dd = f.read(24)
            k = 4 if dd[:4] == b"PK\x07\x08" else 0
            dcrc = struct.unpack("<I", dd[k:k + 4])[0]
            for szlen in (8, 16):          # 32-bit or zip64 sizes; next header must follow
                if dd[k + 4 + szlen:k + 8 + szlen] in (b"PK\x03\x04", b"PK\x01\x02") or len(dd) < k + 8 + szlen:
                    break
            f.seek(start + n_in - len(dec.unused_data) + k + 4 + szlen)
            if c == dcrc and (crc == 0 or crc == dcrc):
                os.replace(dst + ".part", dst); ok += 1; print("ok", name, flush=True)
            else:
                os.remove(dst + ".part"); bad += 1; print("CRC_FAIL", name, flush=True)
            continue
    if start + cs > total:
        print(f"TRUNCATED {name} ({(total - start) / 1e9:.2f} of {cs / 1e9:.2f} GB present)"); bad += 1; break
    dst = os.path.join(OUT, name)
    if not os.path.abspath(dst).startswith(os.path.abspath(OUT)):
        raise SystemExit("unsafe path " + name)
    if name.endswith("/"):
        os.makedirs(dst, exist_ok=True); continue
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    dec = zlib.decompressobj(-15) if meth == 8 else None
    if meth not in (0, 8):
        print("unsupported method", meth, name); f.seek(start + cs); continue
    c = 0; left = cs
    with open(dst + ".part", "wb") as o:
        while left:
            b = f.read(min(left, 1 << 24)); left -= len(b)
            b = dec.decompress(b) if dec else b
            c = zlib.crc32(b, c); o.write(b)
        if dec:
            b = dec.flush(); c = zlib.crc32(b, c); o.write(b)
    if c == crc:
        os.replace(dst + ".part", dst); ok += 1; print("ok", name, flush=True)
    else:
        os.remove(dst + ".part"); bad += 1; print("CRC_FAIL", name, flush=True)
print("SALVAGE_DONE ok", ok, "bad", bad)
