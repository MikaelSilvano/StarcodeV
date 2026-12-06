/*
 * trim_primers: remove the 5' and 3' primer from each read on stdin.
 *
 * usage: trim_primers P5 P3 [window] < reads.txt > trimmed.txt
 *
 * Each primer is located by semi-global (Sellers) alignment inside the first
 * and last `window` bases of the read, so insertions and deletions inside the
 * primer move the cut point instead of leaving primer bases behind. Output has
 * exactly one line per input line; no read is ever dropped. When a primer
 * cannot be found (edit distance above MAXD) or the result would be shorter
 * than MINLEN, the read falls back to a fixed cut of |P5| and |P3| bases.
 * The number of fallbacks is printed to stderr.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXD 8
#define MINLEN 50
#define MAXLINE 4096

/* Best semi-global match of pat in txt[0..n). Returns the edit distance and
 * stores the end offset (exclusive) of the match in *endpos. Ties go to the
 * end closest to m, the expected position when the primer is intact. */
static int best_end(const char *pat, int m, const char *txt, int n, int *endpos)
{
    int prev[256], cur[256];
    int best = m + 1, bend = 0;
    for (int i = 0; i <= m; i++) prev[i] = i;
    for (int j = 1; j <= n; j++) {
        cur[0] = 0;
        for (int i = 1; i <= m; i++) {
            int sub = prev[i - 1] + (pat[i - 1] != txt[j - 1]);
            int del = prev[i] + 1;
            int ins = cur[i - 1] + 1;
            int v = sub < del ? sub : del;
            cur[i] = v < ins ? v : ins;
        }
        int d = cur[m];
        int closer = abs(j - m) < abs(bend - m);
        if (d < best || (d == best && closer)) { best = d; bend = j; }
        memcpy(prev, cur, sizeof(int) * (m + 1));
    }
    *endpos = bend;
    return best;
}

static void reverse(char *s, int n)
{
    for (int i = 0, j = n - 1; i < j; i++, j--) { char t = s[i]; s[i] = s[j]; s[j] = t; }
}

int main(int argc, char **argv)
{
    if (argc < 3) { fprintf(stderr, "usage: %s P5 P3 [window]\n", argv[0]); return 2; }
    const char *p5 = argv[1];
    char p3r[256];
    int m5 = (int)strlen(p5), m3 = (int)strlen(argv[2]);
    int win = argc > 3 ? atoi(argv[3]) : 40;
    if (m5 > 100 || m3 > 100) { fprintf(stderr, "primer too long\n"); return 2; }
    strcpy(p3r, argv[2]);
    reverse(p3r, m3);                      /* aligned against the reversed read tail */

    static char line[MAXLINE], tail[MAXLINE];
    long total = 0, fallback = 0;
    while (fgets(line, sizeof line, stdin)) {
        int len = (int)strcspn(line, "\r\n");
        line[len] = 0;
        total++;
        int start = 0, stop = len, ok = 0;
        if (len >= m5 + m3 + MINLEN) {
            int w5 = win < len ? win : len, w3 = w5;
            int e5, e3;
            int d5 = best_end(p5, m5, line, w5, &e5);
            memcpy(tail, line + len - w3, w3);
            reverse(tail, w3);
            int d3 = best_end(p3r, m3, tail, w3, &e3);
            start = e5;
            stop = len - e3;
            ok = d5 <= MAXD && d3 <= MAXD && stop - start >= MINLEN;
        }
        if (!ok) {
            fallback++;
            start = len > m5 + m3 ? m5 : 0;
            stop = len > m5 + m3 ? len - m3 : len;
        }
        fwrite(line + start, 1, stop - start, stdout);
        fputc('\n', stdout);
    }
    fprintf(stderr, "trim_primers: reads=%ld fallback=%ld\n", total, fallback);
    return 0;
}
