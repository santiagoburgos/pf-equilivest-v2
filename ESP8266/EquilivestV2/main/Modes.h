#ifndef MODES_H
#define MODES_H

#include <Arduino.h>
#include <climits>
#include "VibrationController.h"
#include "UDPHandler.h"
#include "VibrationController.h"

class Modes {
public:
    Modes();
    void inclinationMode(float pitch, unsigned long &timeChange, unsigned long &onTime, unsigned long &offTime, boolean &isOn, boolean &alarmPin, int vibrationPin);
    void tenMeterWalkMode(float roll, unsigned long &vibTime, unsigned long refTime, unsigned long vibDuration, boolean &isRef, char &currentSide, char &lastSide, boolean &sideChanged, boolean &alarmPin, int vibrationPin);
    String getMessage(float pitch, float roll, float yaw, float gyroX, float gyroY, float gyroZ, int messageIndex);
    void handleData(boolean isConnected, unsigned long &lastSendTime, String msg, String &fallRisk, int &messageIndex, VibrationController &motorHandler, UDPHandler &udpHandler);

    const unsigned int VALUES_PER_SECOND = 200;
    const unsigned int interval = 1000 / VALUES_PER_SECOND;
};

#endif
