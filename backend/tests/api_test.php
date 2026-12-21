<?php
declare(strict_types=1);

/**
 * Automated PHP Backend Unit & Contract Test Suite (runs in backend-ci.yml).
 * Verifies Sepsis-3/SIRS bedside math, input validation, and Hospital B CSV loading.
 */

require_once __DIR__ . '/../src/ClinicalHelper.php';

$passed = 0;
$failed = 0;

function assertTrue(bool $condition, string $label): void
{
    global $passed, $failed;
    if ($condition) {
        echo "[PASS] {$label}\n";
        $passed++;
    } else {
        echo "[FAIL] {$label}\n";
        $failed++;
    }
}

// Test 1: Coupled Sepsis-3 / SIRS bedside indices for septic shock patient
$indices = ClinicalHelper::computeBedsideIndices([
    'HR' => 120, 'SBP' => 80, 'MAP' => 55, 'DBP' => 45,
    'Temp' => 39.1, 'Resp' => 26, 'PaCO2' => 29,
    'WBC' => 18.5, 'BUN' => 44, 'Creatinine' => 2.0,
]);
assertTrue(abs($indices['Shock_Index'] - 1.5) < 0.001, 'Shock Index calculation (120/80 = 1.5)');
assertTrue($indices['SIRS_Score'] === 4, 'SIRS Score detects 4/4 criteria');
assertTrue($indices['qSOFA_Proxy'] === 2, 'qSOFA Proxy detects 2/2 criteria');
assertTrue(abs($indices['BUN_Creat_Ratio'] - 22.0) < 0.01, 'BUN/Creatinine ratio (44/2 = 22.0)');

// Test 2: Clinical validation accepts healthy vitals
$okErrors = ClinicalHelper::validateFeatures(['HR' => 74, 'SBP' => 120, 'Temp' => 36.8, 'Lactate' => 1.1]);
assertTrue(count($okErrors) === 0, 'Valid physiological inputs pass validation');

// Test 3: Clinical validation catches impossible values
$badErrors = ClinicalHelper::validateFeatures(['HR' => 500, 'O2Sat' => 150]);
assertTrue(count($badErrors) === 2, 'Out-of-range physiological inputs rejected cleanly');

// Test 4: Hospital B sample dataset CSV loads cleanly
$csvPath = dirname(__DIR__, 2) . '/data/hospital_b_emory_sample.csv';
$rows = ClinicalHelper::readCsv($csvPath);
assertTrue(count($rows) === 20, 'Hospital B Emory sample CSV loads 20 untouched records');

echo "\nPHP Test Summary: {$passed} passed, {$failed} failed.\n";
exit($failed > 0 ? 1 : 0);
