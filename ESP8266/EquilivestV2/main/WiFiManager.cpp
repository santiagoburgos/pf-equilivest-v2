#include "WiFiManager.h"

bool WiFiManager::begin() {
  WiFi.hostname("Name");
  WiFi.begin(ssid, password);
  int retries = 0;
  while (WiFi.status() != WL_CONNECTED) {
    delay(400);
    Serial.print(".");
    retries++;
    if (retries >= 30) {
      Serial.println("");
      Serial.println("Failed to connect to WiFi. Working offline...");
      break;
    }
  }
  if (WiFi.status() == WL_CONNECTED) {
    Serial.println("");
    Serial.println("WiFi connected");
    Serial.print("IP address: ");
    Serial.println(WiFi.localIP());
    return true;
  }
  return false;
}
