#ifndef UDPHANDLER_H
#define UDPHANDLER_H

#include <WiFiUdp.h>

class UDPHandler {
  public:
    void begin();
    void send(String msg);
    String receive();
  
  private:
    WiFiUDP UdpSend;
    WiFiUDP UdpReceive;
    const char* ip = "192.168.94.115";
    unsigned int sendPort = 12345;
    unsigned int receivePort = 9999;
};

#endif
