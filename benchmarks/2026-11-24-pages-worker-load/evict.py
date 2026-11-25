"""Drop the given files and directory trees from the page cache, so the next
start reads them from disk as after a restart. Needs no root: POSIX_FADV_DONTNEED
evicts clean pages of any file the caller can open."""
import os
import sys

count = size = 0
for root in sys.argv[1:]:
    paths = [root] if os.path.isfile(root) else (os.path.join(d, f) for d, _, fs in os.walk(root) for f in fs)
    for path in paths:
        try:
            fd = os.open(path, os.O_RDONLY)
        except OSError:
            continue
        try:
            size += os.fstat(fd).st_size
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            count += 1
        finally:
            os.close(fd)
print(f"evicted {count} files, {size >> 20} MiB")
