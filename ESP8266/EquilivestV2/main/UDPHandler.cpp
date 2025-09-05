#include "UDPHandler.h"
#include <Arduino.h>
void UDPHandler::begin() {
  UdpSend.begin(sendPort);
  UdpReceive.begin(receivePort);
}

void UDPHandler::send(String msg) {
  UdpSend.beginPacket(ip, sendPort);
  UdpSend.print(msg);
  UdpSend.endPacket();
}

String UDPHandler::receive() {
  String incomingMessage = "";
  int packetSize = UdpReceive.parsePacket();
  if (packetSize) {
    while (UdpReceive.available()) {
      incomingMessage += (char)UdpReceive.read();
    }
  }
  return incomingMessage;
}