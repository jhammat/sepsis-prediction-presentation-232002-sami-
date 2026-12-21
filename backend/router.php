<?php
declare(strict_types=1);

/**
 * router.php — Entrypoint for PHP's built-in server (used in Docker & local testing).
 * Routes every request to public/index.php cleanly.
 */

$path = parse_url($_SERVER['REQUEST_URI'] ?? '/', PHP_URL_PATH);
$staticFile = __DIR__ . '/public' . $path;

if ($path !== '/' && is_file($staticFile)) {
    return false;
}

require __DIR__ . '/public/index.php';
