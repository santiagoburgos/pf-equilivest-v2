#include "Modes.h"

Modes::Modes() {}

void Modes::inclinationMode(float pitch, unsigned long &timeChange, unsigned long &onTime, unsigned long &offTime, boolean &isOn, boolean &alarmPin, int vibrationPin) {
  unsigned long currentTime = millis();

  if (abs(pitch) < 3) {
        digitalWrite(vibrationPin, LOW);
        isOn = false;
        timeChange = millis();
        onTime = 0;
        offTime = 0;
        alarmPin = false;
    } else {
      int ranges[][2] = {{3, 5}, {5, 10}, {10, 15}, {15, 20}, {20, INT_MAX}};
      int times[][2] = {{15, 15}, {80, 15}, {100, 15}, {150, 15}, {200, 15}};

      for (int i = 0; i < 5; i++) {
        if (abs(pitch) >= ranges[i][0] && abs(pitch) < ranges[i][1]) {
            onTime = times[i][0];
            offTime = times[i][1];
            alarmPin = true;
            break;
        }
      }

      if (!isOn && (currentTime - timeChange > offTime)) {
        digitalWrite(vibrationPin, HIGH);
        isOn = true;
        timeChange = millis();
      } else if (isOn && (currentTime - timeChange > onTime)) {
        digitalWrite(vibrationPin, LOW);
        isOn = false;
        timeChange = millis();
      }
    }
}

void Modes::tenMeterWalkMode(float roll, unsigned long &vibTime, unsigned long refTime, unsigned long vibDuration, boolean &isRef, char &currentSide, char &lastSide, boolean &sideChanged, boolean &alarmPin, int vibrationPin) {
    unsigned long currentTime = millis();
    if ((currentTime - vibTime) > refTime) {
        isRef = false;
    }

    currentSide = (roll > 0) ? 'r' : 'l';

    if (currentSide != lastSide) {
        sideChanged = true;
    }

    if (!isRef && abs(roll) > 3.7 && sideChanged) {
      digitalWrite(vibrationPin, HIGH);
      lastSide = currentSide;
      isRef = true;
      vibTime = currentTime;
      sideChanged = false;
      alarmPin = true;
    } else if ((currentTime - vibTime) > vibDuration) {
      digitalWrite(vibrationPin, LOW);
      alarmPin = false;
    }
}

String Modes::getMessage(float pitch, float roll, float yaw, float gyroX, float gyroY, float gyroZ, int messageIndex) {
    return String(pitch) + '\t' + String(roll) + '\t' + String(yaw) + '\t' +
           String(gyroX) + '\t' + String(gyroY) + '\t' + String(gyroZ) + '\t' +
           String(messageIndex);
}

void Modes::handleData(boolean isConnected, unsigned long &lastSendTime, String msg, String &fallRisk, int &messageIndex, VibrationController &motorHandler, UDPHandler &udpHandler) {
    unsigned long currentTime = millis();
    if (currentTime - lastSendTime >= interval) {

      if (isConnected) {
        udpHandler.send(msg);
        messageIndex++; //We want to asociate an index to each message, we increase it only when we send a new message 

        if(messageIndex >= VALUES_PER_SECOND){
          messageIndex = 0;
        }
        String receivedData = udpHandler.receive();
        if (receivedData != "") {
            fallRisk = receivedData;
            // Serial.println(fallRisk);
        }

        motorHandler.control(fallRisk.toInt());
        

      } else {
          Serial.println(fallRisk);
          motorHandler.control(100); //This is for testing, change the value between 0 and 100 to change the vibration intensity
      }
      lastSendTime = currentTime;

    }
}
