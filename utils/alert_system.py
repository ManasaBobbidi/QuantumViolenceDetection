import pygame
import time
import requests
from datetime import datetime
import cv2
import os
import numpy as np
import math
import pywhatkit as kit
import pyautogui
import threading
import webbrowser


class AlertSystem:

    def __init__(self, bot_token, chat_id):

        self.bot_token = bot_token
        self.chat_id = chat_id
        # self.whatsapp_number = "+91XXXXXXXXXX" # Replace with your WhatsApp number
        # self.whatsapp_lock = threading.Lock()

        pygame.mixer.init()

        self.last_alert = 0
        self.cooldown = 2.5

        # folder for alerts
        self.alert_folder = "alerts/screenshots"
        os.makedirs(self.alert_folder, exist_ok=True)

        # create buzzer sound
        self.buzzer = self.generate_buzzer()

    # -------------------------
    # Send WhatsApp Alert
    # -------------------------
    def send_whatsapp(self, image_path):

        with self.whatsapp_lock:

            try:

                # -------------------------
                # Close existing WhatsApp tab
                # -------------------------
                pyautogui.hotkey("ctrl", "w")
                time.sleep(1)

                # -------------------------
                # Open fresh WhatsApp Web
                # -------------------------
                webbrowser.open("https://web.whatsapp.com")


                # wait for whatsapp to load
                time.sleep(8)

                # -------------------------
                # Send Image
                # -------------------------
                kit.sendwhats_image(
                    receiver=self.whatsapp_number,
                    img_path=image_path,
                    caption="⚠ Weapon Detected!",
                    wait_time=10,
                    tab_close=True
                )


            except Exception as e:

                print("WhatsApp error:", e)

    def generate_buzzer(self):

        sample_rate = 44100
        duration = 0.4
        frequency = 1000

        frames = int(sample_rate * duration)

        arr = np.zeros((frames,2),dtype=np.int16)

        for i in range(frames):

            value = int(32767 * math.sin(2 * math.pi * frequency * i / sample_rate))

            arr[i][0] = value
            arr[i][1] = value

        return pygame.sndarray.make_sound(arr)


    def trigger(self, frame):

        now = time.time()

        if now - self.last_alert < self.cooldown:
            return

        self.buzzer.play()

        filename = f"alert_{datetime.now().strftime('%H%M%S')}.jpg"
        filepath = os.path.join(self.alert_folder, filename)

        cv2.imwrite(filepath, frame)

        # -------------------------
        # Telegram Alert
        # -------------------------
        url = f"https://api.telegram.org/bot{self.bot_token}/sendPhoto"

        with open(filepath, "rb") as photo:

            requests.post(
                url,
                data={"chat_id": self.chat_id},
                files={"photo": photo}
            )

        # -------------------------
        # WhatsApp Alert (Async Thread)
        # -------------------------
        # try:

        #     threading.Thread(
        #         target=self.send_whatsapp,
        #         args=(filepath,),
        #         daemon=True
        #     ).start()

        # except Exception as e:

        #     print("WhatsApp alert failed:", e)

        self.last_alert = now


