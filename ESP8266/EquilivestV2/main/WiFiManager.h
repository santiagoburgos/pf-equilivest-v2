#ifndef WIFIMANAGER_H
#define WIFIMANAGER_H

#include <ESP8266WiFi.h>

class WiFiManager {
  public:
    bool begin();
  
  private:
    const char* ssid = "moto_g82";
    const char* password = "holaholahola";
};

#endif
