<?php
declare(strict_types=1);

/**
 * ClinicalHelper.php
 * Helper functions for the PHP REST API:
 * - Validates incoming patient vital signs & lab inputs
 * - Computes Sepsis-3 / SIRS bedside indices directly in PHP
 * - Loads the Hospital B Emory sample CSV dataset
 * - Forwards inference requests to the Python ML microservice over HTTP
 */

class ClinicalHelper
{
    /**
     * Computes the 6 coupled hemodynamic & Sepsis-3/SIRS indices in PHP
     * so we have fast validation & independent verification alongside Python.
     */
    public static function computeBedsideIndices(array $features): array
    {
        $hr   = (float)($features['HR'] ?? 80.0);
        $sbp  = max((float)($features['SBP'] ?? 120.0), 40.0);
        $map  = max((float)($features['MAP'] ?? 80.0), 30.0);
        $dbp  = (float)($features['DBP'] ?? 70.0);
        $temp = (float)($features['Temp'] ?? 36.9);
        $resp = (float)($features['Resp'] ?? 16.0);
        $paco2 = (float)($features['PaCO2'] ?? 40.0);
        $wbc  = (float)($features['WBC'] ?? 8.5);
        $bun  = (float)($features['BUN'] ?? 15.0);
        $creat = max((float)($features['Creatinine'] ?? 0.9), 0.1);

        // Coupled clinical ratios from Sepsis-3 & SIRS literature
        $shockIndex    = round($hr / $sbp, 4);
        $modShockIndex = round($hr / $map, 4);
        $pulsePressure = round($sbp - $dbp, 2);
        $bunCreatRatio = round($bun / $creat, 2);

        // SIRS criteria count (0 to 4)
        $sirsScore =
            (($temp > 38.0 || $temp < 36.0) ? 1 : 0) +
            (($hr > 90.0) ? 1 : 0) +
            (($resp > 20.0 || $paco2 < 32.0) ? 1 : 0) +
            (($wbc > 12.0 || $wbc < 4.0) ? 1 : 0);

        // qSOFA bedside proxy (0 to 2)
        $qsofaProxy =
            (($sbp <= 100.0) ? 1 : 0) +
            (($resp >= 22.0) ? 1 : 0);

        return [
            'Shock_Index'     => $shockIndex,
            'Mod_Shock_Index' => $modShockIndex,
            'Pulse_Pressure'  => $pulsePressure,
            'BUN_Creat_Ratio' => $bunCreatRatio,
            'SIRS_Score'      => $sirsScore,
            'qSOFA_Proxy'     => $qsofaProxy,
        ];
    }

    /**
     * Basic sanity check on vital signs so bad JSON values are caught cleanly.
     */
    public static function validateFeatures(array $features): array
    {
        $errors = [];
        $bounds = [
            'HR'         => [20, 260],
            'O2Sat'      => [40, 100],
            'Temp'       => [30, 44],
            'SBP'        => [30, 280],
            'MAP'        => [20, 220],
            'Resp'       => [2, 80],
            'Lactate'    => [0.1, 30],
            'WBC'        => [0.1, 100],
            'Creatinine' => [0.1, 25],
        ];

        foreach ($bounds as $key => [$min, $max]) {
            if (isset($features[$key]) && $features[$key] !== '') {
                if (!is_numeric($features[$key])) {
                    $errors[] = "{$key} must be numeric.";
                } else {
                    $val = (float)$features[$key];
                    if ($val < $min || $val > $max) {
                        $errors[] = "{$key} ({$val}) is outside safe clinical bounds [{$min}, {$max}].";
                    }
                }
            }
        }

        return $errors;
    }

    /**
     * Reads a CSV file from the shared data/ folder into an array of associative rows.
     */
    public static function readCsv(string $filePath): array
    {
        if (!file_exists($filePath) || !is_readable($filePath)) {
            return [];
        }

        $rows = [];
        if (($handle = fopen($filePath, 'r')) !== false) {
            $headers = fgetcsv($handle);
            if ($headers !== false) {
                while (($data = fgetcsv($handle)) !== false) {
                    if (count($data) === count($headers)) {
                        $row = [];
                        foreach ($headers as $i => $col) {
                            $val = $data[$i];
                            $row[$col] = is_numeric($val) ? (float)$val : $val;
                        }
                        $rows[] = $row;
                    }
                }
            }
            fclose($handle);
        }
        return $rows;
    }

    /**
     * Calls the internal Python ML inference engine over HTTP JSON.
     */
    public static function callMlService(string $baseUrl, string $path, string $method = 'GET', ?array $payload = null): array
    {
        $url = rtrim($baseUrl, '/') . '/' . ltrim($path, '/');

        if (function_exists('curl_init')) {
            $ch = curl_init($url);
            curl_setopt($ch, CURLOPT_RETURNTRANSFER, true);
            curl_setopt($ch, CURLOPT_TIMEOUT, 20);
            curl_setopt($ch, CURLOPT_CONNECTTIMEOUT, 5);
            curl_setopt($ch, CURLOPT_HTTPHEADER, ['Content-Type: application/json', 'Accept: application/json']);

            if (strtoupper($method) === 'POST') {
                curl_setopt($ch, CURLOPT_POST, true);
                curl_setopt($ch, CURLOPT_POSTFIELDS, json_encode($payload ?? []));
            }

            $body = curl_exec($ch);
            $status = (int)curl_getinfo($ch, CURLINFO_HTTP_CODE);
            $err = curl_error($ch);
            curl_close($ch);

            if ($body === false || $status === 0) {
                return ['ok' => false, 'status' => 502, 'error' => "ML service unreachable: {$err}"];
            }

            $decoded = json_decode($body, true);
            return [
                'ok' => $status >= 200 && $status < 300,
                'status' => $status,
                'data' => is_array($decoded) ? $decoded : ['raw' => $body],
            ];
        }

        // Fallback using PHP streams if cURL extension is unavailable
        $opts = [
            'http' => [
                'method' => strtoupper($method),
                'header' => "Content-Type: application/json\r\nAccept: application/json\r\n",
                'timeout' => 20,
                'ignore_errors' => true,
            ],
        ];
        if (strtoupper($method) === 'POST') {
            $opts['http']['content'] = json_encode($payload ?? []);
        }

        $context = stream_context_create($opts);
        $body = @file_get_contents($url, false, $context);
        if ($body === false) {
            return ['ok' => false, 'status' => 502, 'error' => 'ML service unreachable via stream.'];
        }

        $decoded = json_decode($body, true);
        return ['ok' => true, 'status' => 200, 'data' => is_array($decoded) ? $decoded : []];
    }
}
