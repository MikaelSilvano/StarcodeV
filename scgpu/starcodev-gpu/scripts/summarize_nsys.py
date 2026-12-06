#!/usr/bin/env python3
# summarize_nsys.py
# Summary of one Nsight Systems report exported to SQLite
# (nsys export --type sqlite REPORT.nsys-rep):
#   session_s        duration of the profiling session (ANALYSIS_DETAILS)
#   kernel_s         summed duration of all CUDA kernels
#   memcpy_s         summed duration of host-device copies
#   peak_device_MiB  peak device memory from the memory-usage events
#                    (needs nsys profile --cuda-memory-usage=true)
# followed by the total time and launch count of every kernel.
#
#   python3 summarize_nsys.py REPORT.sqlite
import sqlite3
import sys


def main():
    if len(sys.argv) != 2:
        sys.exit('usage: summarize_nsys.py REPORT.sqlite')
    database = sqlite3.connect(sys.argv[1])
    query = lambda sql: database.execute(sql).fetchall()
    tables = {row[0] for row in
              query("SELECT name FROM sqlite_master WHERE type = 'table'")}

    session_s = ''
    if 'ANALYSIS_DETAILS' in tables:
        columns = {row[1] for row in query('PRAGMA table_info(ANALYSIS_DETAILS)')}
        if 'duration' in columns:
            session_s = '%.3f' % (query('SELECT duration FROM ANALYSIS_DETAILS')[0][0] / 1e9)
    names = dict(query('SELECT id, value FROM StringIds'))
    kernels = query('SELECT start, end, shortName FROM CUPTI_ACTIVITY_KIND_KERNEL')
    kernel_s = sum(end - start for start, end, _ in kernels) / 1e9
    memcpy_s = 0.0
    if 'CUPTI_ACTIVITY_KIND_MEMCPY' in tables:
        memcpy_s = sum(end - start for start, end in
                       query('SELECT start, end FROM CUPTI_ACTIVITY_KIND_MEMCPY')) / 1e9
    peak_mib = ''
    if 'CUDA_GPU_MEMORY_USAGE_EVENTS' in tables:
        current = peak = 0
        for size, operation in query('SELECT bytes, memoryOperationType FROM '
                                     'CUDA_GPU_MEMORY_USAGE_EVENTS ORDER BY start'):
            current += size if operation == 0 else -size
            peak = max(peak, current)
        peak_mib = '%.1f' % (peak / 2 ** 20)

    print('session_s\t%s' % session_s)
    print('kernel_s\t%.3f' % kernel_s)
    print('memcpy_s\t%.3f' % memcpy_s)
    print('peak_device_MiB\t%s' % peak_mib)
    per_kernel = {}
    for start, end, name_id in kernels:
        name = names.get(name_id, str(name_id))
        total, launches = per_kernel.get(name, (0, 0))
        per_kernel[name] = (total + end - start, launches + 1)
    print('kernel\ttotal_s\tlaunches')
    for name, (total, launches) in sorted(per_kernel.items(), key=lambda x: -x[1][0]):
        print('%s\t%.4f\t%d' % (name, total / 1e9, launches))


if __name__ == '__main__':
    main()
