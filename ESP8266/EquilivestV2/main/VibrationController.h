#ifndef VIBRATIONCONTROLLER_H
#define VIBRATIONCONTROLLER_H

class VibrationController {
  public:
    void begin(int pin);
    void control(int fallRisk);
  
  private:
    int vibPin;
    bool on = false;
    unsigned long time_change;
    int period = 1000;
};

#endif
