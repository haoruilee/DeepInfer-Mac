"""Reads a file with F_NOCACHE in fixed-size blocks until terminated, then prints what it did.

  python ssd_reader.py <file> <KiB per read> [seconds]
A separate process for the decode probe: the same reads as its in-process helper, from outside the process.
"""
import fcntl, json, mmap, os, signal, sys, time

path, kib = sys.argv[1], int(sys.argv[2])
limit = float(sys.argv[3]) if len(sys.argv) > 3 else 600.0
stop = []
signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
signal.signal(signal.SIGINT, lambda *_: stop.append(1))
fd = os.open(path, os.O_RDONLY)
fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
n, size = kib << 10, os.fstat(fd).st_size
buf, off, reads, start = mmap.mmap(-1, n), 0, 0, time.time()
cpu0 = time.process_time()
while not stop and time.time() - start < limit:
    os.preadv(fd, [buf], off)
    reads += 1
    off = off + n if off + 2 * n <= size else 0
print(json.dumps(dict(pid=os.getpid(), reads=reads, seconds=round(time.time() - start, 2), cpu_s=round(time.process_time() - cpu0, 3),
                      t_start=round(start, 2), t_end=round(time.time(), 2))), flush=True)
