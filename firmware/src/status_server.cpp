#include <Arduino.h>
#include "esp_http_server.h"
#include "as5600.h"
#include "ps4_controller.h"
#include "status_server.h"

// The camera board's viewer page reads /mode from here across origins.
static void commonHeaders(httpd_req_t* request, const char* type) {
  httpd_resp_set_type(request, type);
  httpd_resp_set_hdr(request, "Cache-Control", "no-store");
  httpd_resp_set_hdr(request, "Access-Control-Allow-Origin", "*");
}

static esp_err_t sendBuffer(httpd_req_t* request, const char* type, const char* body, int length, int size) {
  if (length < 0 || length >= size) return httpd_resp_send_500(request);
  commonHeaders(request, type);
  return httpd_resp_send(request, body, length);
}

static esp_err_t modeHandler(httpd_req_t* request) {
  commonHeaders(request, "text/plain");
  return httpd_resp_sendstr(request, driveModeName());
}

static esp_err_t encoderHandler(httpd_req_t* request) {
  const auto diagnostics = readEncoderDiagnostics();
  const auto& sample = diagnostics.sample;
  char response[256];
  const int length = snprintf(response, sizeof(response),
      "{\"left\":{\"status\":\"%s\",\"count\":%lld},"
      "\"right\":{\"status\":\"%s\",\"count\":%lld},\"sample_age_ms\":%lu}\n",
      encoderStateName(diagnostics.left), sample.left,
      encoderStateName(diagnostics.right), sample.right,
      static_cast<unsigned long>(millis() - sample.sampledAt));
  return sendBuffer(request, "application/json", response, length, sizeof(response));
}

static esp_err_t linkHandler(httpd_req_t* request) {
  uint32_t timeouts, gaps, longest;
  readDriveLinkStats(timeouts, gaps, longest);
  char response[160];
  const int length = snprintf(response, sizeof(response),
      "{\"mode\":\"%s\",\"timeouts\":%lu,\"gaps_over_100ms\":%lu,\"longest_gap_ms\":%lu,"
      "\"uptime_s\":%lu}\n",
      driveModeName(), static_cast<unsigned long>(timeouts), static_cast<unsigned long>(gaps),
      static_cast<unsigned long>(longest), static_cast<unsigned long>(millis() / 1000));
  return sendBuffer(request, "application/json", response, length, sizeof(response));
}

static esp_err_t indexHandler(httpd_req_t* request) {
  static const char page[] =
      "PEO motor board\n"
      "  /mode      MANUAL or AUTONOMOUS\n"
      "  /encoders  wheel encoder status and counts\n"
      "  /link      controller link gaps and timeouts since boot\n";
  commonHeaders(request, "text/plain");
  return httpd_resp_send(request, page, sizeof(page) - 1);
}

bool startStatusServer() {
  httpd_config_t config = HTTPD_DEFAULT_CONFIG();
  config.server_port = 81;
  config.core_id = 0;  // keep the UDP receiver and motor task alone on core 1
  config.max_open_sockets = 3;
  config.lru_purge_enable = true;
  httpd_handle_t server = nullptr;
  const httpd_uri_t routes[] = {
      {"/", HTTP_GET, indexHandler, nullptr},
      {"/mode", HTTP_GET, modeHandler, nullptr},
      {"/encoders", HTTP_GET, encoderHandler, nullptr},
      {"/link", HTTP_GET, linkHandler, nullptr},
  };
  if (httpd_start(&server, &config) != ESP_OK) {
    Serial.println("Status server startup failed");
    return false;
  }
  for (const auto& route : routes) {
    if (httpd_register_uri_handler(server, &route) != ESP_OK) {
      httpd_stop(server);
      Serial.println("Status route registration failed");
      return false;
    }
  }
  Serial.println("Status pages on port 81: /mode /encoders /link");
  return true;
}
