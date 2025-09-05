#ifndef BUTTONHANDLER_H
#define BUTTONHANDLER_H

class ButtonHandler {
  public:
    ButtonHandler(int pin);
    bool read();
    bool isPressed();

  
  private:
    int buttonPin;
    bool lastButtonState;
    bool buttonPressed;  
};

#endif
