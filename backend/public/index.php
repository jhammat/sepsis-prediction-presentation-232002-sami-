<?php
declare(strict_types=1);

/**
 * SepsisLab 2026 — Mandatory PHP 8.3 REST API Gateway
 *
 * This PHP backend sits between the Next.js frontend and the Python ML engine:
 *   Next.js UI (:3000)  --->  PHP 8.3 REST API (:8000)  --->  Python ML Engine (:5000)
 *
 * Easy Viva Guide:
 * - Change CORS origins or API version badge right below.
 * - Routes are handled in the switch block at the bottom of this file.
 */

require_once __DIR__ . '/../src/ClinicalHelper.php';

// --- CORS headers so Next.js frontend (port 3000) can call PHP API (port 8000) cleanly ---
$allowedOrigin = getenv('CORS_ORIGIN') ?: '*';
header("Access-Control-Allow-Origin: {$allowedOrigin}");
header('Access-Control-Allow-Methods: GET, POST, OPTIONS');
header('Access-Control-Allow-Headers: Content-Type, Authorization, X-Requested-With');
header('Content-Type: application/json; charset=utf-8');
header('X-Powered-By-Stack: SepsisLab-PHP-8.3-API');

// Respond immediately to browser CORS preflight OPTIONS requests
if ($_SERVER['REQUEST_METHOD'] === 'OPTIONS') {
    http_response_code(204);
    exit;
}

// Config from environment variables (see .env.example and compose.yaml)
$mlServiceUrl = getenv('ML_SERVICE_URL') ?: 'http://ml-service:5000';
$dataDir = getenv('DATA_DIR') ?: (is_dir(__DIR__ . '/../data') ? __DIR__ . '/../data' : dirname(__DIR__, 2) . '/data');

// Parse requested route path cleanly
$requestUri = parse_url($_SERVER['REQUEST_URI'] ?? '/', PHP_URL_PATH) ?: '/';
$method = strtoupper($_SERVER['REQUEST_METHOD'] ?? 'GET');

// Helper function to send a clean JSON response
function sendJson(array $payload, int $statusCode = 200): void
{
    http_response_code($statusCode);
    echo json_encode($payload, JSON_PRETTY_PRINT | JSON_UNESCAPED_SLASHES);
    exit;
}

// Helper function to parse JSON body on POST requests
function readJsonBody(): array
{
    $raw = file_get_contents('php://input');
    if ($raw === false || trim($raw) === '') {
        return [];
    }
    $decoded = json_decode($raw, true);
    return is_array($decoded) ? $decoded : [];
}

// --- API ROUTES ---

// 1. Root info route (nice summary if someone opens http://localhost:8000 directly)
if ($requestUri === '/' || $requestUri === '/api') {
    sendJson([
        'service'      => 'SepsisLab 2026 PHP REST API',
        'version'      => '2026.2.0',
        'php_version'  => PHP_VERSION,
        'architecture' => 'Next.js Frontend -> PHP 8.3 REST API -> Python Conformal ML Engine',
        'research'     => 'Conformalized Domain-Debiased Early Sepsis Triage (Hospital A -> Hospital B)',
        'routes'       => [
            'GET /api/health',
            'GET /api/metadata',
            'GET /api/dataset',
            'POST /api/predict',
            'POST /api/predict-batch',
        ],
    ]);
}

// 2. Health check route (used by Docker, CI E2E gate, and the UI header live status pill)
if ($requestUri === '/api/health' && $method === 'GET') {
    $mlHealth = ClinicalHelper::callMlService($mlServiceUrl, '/api/health', 'GET');
    sendJson([
        'status'        => 'ok',
        'api_runtime'   => 'PHP ' . PHP_VERSION,
        'served_by'     => 'php-backend-api',
        'cors_enabled'  => true,
        'ml_connected'  => $mlHealth['ok'],
        'ml_engine'     => $mlHealth['ok'] ? $mlHealth['data'] : ['status' => 'unreachable', 'error' => $mlHealth['error'] ?? ''],
        'timestamp_utc' => gmdate('Y-m-d\TH:i:s\Z'),
    ]);
}

// 3. Metadata route (returns clinical schema, Hospital A->B ablation, conformal stats & citations)
if ($requestUri === '/api/metadata' && $method === 'GET') {
    $mlMeta = ClinicalHelper::callMlService($mlServiceUrl, '/api/metadata', 'GET');
    if (!$mlMeta['ok']) {
        sendJson([
            'error'   => 'Could not retrieve metadata from Python ML engine.',
            'details' => $mlMeta['error'] ?? 'Upstream error',
        ], 502);
    }

    $data = $mlMeta['data'];
    $data['api_gateway'] = [
        'language'     => 'PHP ' . PHP_VERSION,
        'cors_enabled' => true,
        'architecture' => 'Next.js UI -> PHP 8.3 REST API -> Python Flask ML Engine',
    ];
    sendJson($data, 200);
}

// 4. Sample Dataset route (serves real untouched Hospital B Emory ICU records from data/)
if ($requestUri === '/api/dataset' && $method === 'GET') {
    $sampleFile = rtrim($dataDir, '/\\') . DIRECTORY_SEPARATOR . 'hospital_b_emory_sample.csv';
    $rows = ClinicalHelper::readCsv($sampleFile);
    sendJson([
        'dataset'        => 'PhysioNet/CinC Challenge 2019 — Untouched Hospital B (Emory University) Sample Cohort',
        'total_patients' => 40336,
        'hosp_a_train'   => 16268,
        'hosp_a_cal'     => 4068,
        'hosp_b_test'    => 20000,
        'sample_count'   => count($rows),
        'served_by'      => 'php-backend-api',
        'records'        => $rows,
    ], 200);
}

// 5. Live Single-Patient Conformal Prediction route (validates in PHP, scores in Python ML)
if ($requestUri === '/api/predict' && $method === 'POST') {
    $body = readJsonBody();
    $features = isset($body['features']) && is_array($body['features']) ? $body['features'] : [];

    // Validate clinical bounds directly in PHP before hitting ML service
    $validationErrors = ClinicalHelper::validateFeatures($features);
    if (!empty($validationErrors)) {
        sendJson([
            'error'             => 'Clinical input validation failed in PHP API.',
            'validation_errors' => $validationErrors,
        ], 422);
    }

    // Compute coupled Sepsis-3/SIRS indices in PHP as an independent audit check
    $phpIndices = ClinicalHelper::computeBedsideIndices($features);

    $mlResp = ClinicalHelper::callMlService($mlServiceUrl, '/api/predict', 'POST', $body);
    if (!$mlResp['ok']) {
        sendJson([
            'error'       => 'Python ML inference service failed.',
            'details'     => $mlResp['error'] ?? 'Upstream error',
            'php_indices' => $phpIndices,
        ], 502);
    }

    $result = $mlResp['data'];
    $result['api_gateway'] = [
        'served_by'       => 'PHP ' . PHP_VERSION . ' REST API',
        'validated_in_php' => true,
        'php_bedside_audit' => $phpIndices,
    ];
    sendJson($result, 200);
}

// 6. Batch Hospital B Cohort Evaluation route
if ($requestUri === '/api/predict-batch' && $method === 'POST') {
    $body = readJsonBody();
    $mlResp = ClinicalHelper::callMlService($mlServiceUrl, '/api/predict-batch', 'POST', $body);
    if (!$mlResp['ok']) {
        sendJson([
            'error'   => 'Batch inference failed on Python ML engine.',
            'details' => $mlResp['error'] ?? 'Upstream error',
        ], 502);
    }

    $result = $mlResp['data'];
    $result['served_by'] = 'PHP ' . PHP_VERSION . ' REST API';
    sendJson($result, 200);
}

// Fallback 404 for unknown routes
sendJson([
    'error' => 'Endpoint not found on SepsisLab PHP API.',
    'path'  => $requestUri,
], 404);
