-- Runtime API calls inside one cudaProfilerStart/Stop range.
SELECT s.value AS api, r.returnValue AS status, count(*) AS calls
FROM CUPTI_ACTIVITY_KIND_RUNTIME AS r
JOIN StringIds AS s ON s.id = r.nameId
WHERE s.value LIKE 'cudaStreamSynchronize%'
   OR s.value LIKE 'cudaDeviceSynchronize%'
GROUP BY s.value, r.returnValue
ORDER BY s.value, r.returnValue;
