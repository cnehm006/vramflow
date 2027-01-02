-- Nsight Systems 2025.6.1, one process. Pair by API submission order,
-- then compare the GPU intervals. Each pair starts its own clock.
WITH copies AS (
    SELECT row_number() OVER (ORDER BY r.start) AS seq,
           m.copyKind, m.streamId, m.start, m.end
    FROM CUPTI_ACTIVITY_KIND_MEMCPY AS m
    JOIN CUPTI_ACTIVITY_KIND_RUNTIME AS r USING (correlationId)
    JOIN StringIds AS s ON s.id = r.nameId
    WHERE s.value LIKE 'cudaMemcpyAsync%' AND m.bytes = 393216
), pairs AS (
    SELECT (a.seq + 1) / 2 AS pair, min(a.start, b.start) AS origin,
           a.start AS d0, a.end AS d1, b.start AS h0, b.end AS h1
    FROM copies AS a JOIN copies AS b ON b.seq = a.seq + 1
    WHERE a.seq % 2 = 1 AND a.copyKind = 2 AND b.copyKind = 1
      AND a.streamId <> b.streamId
)
SELECT pair, d0 - origin AS d2h_start_ns, d1 - origin AS d2h_end_ns,
       h0 - origin AS h2d_start_ns, h1 - origin AS h2d_end_ns,
       max(0, min(d1, h1) - max(d0, h0)) AS overlap_ns
FROM pairs ORDER BY pair;
