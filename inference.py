import numpy as np
import matplotlib.pyplot as plt
import time
import serial
import csv
import torch
from src.inference.maupiti import *
from src.training.utils import load_calibration
import csv
import tqdm
import shutil
from typing import TextIO


# Parameters
ser = serial.Serial()
# com_addr = 'COM4'
com_addr = 'COM3'
# model_name = 'best_model_hand_scripted.pth'
# class_names = ["EMPTY", "HAND", "HANDOBJECT", "OBJECT"]
model_name = 'pose_work_single\\best_model_pose_scripted.pth'
class_names = ['EMPTY', 'STANDING', 'BOTHARMS', 'RIGHTARM', 'NEW CLASS']

VERBOSE_LEVEL = 0

# Find an integer approximation of the fractions needed for calibration
# using one integer multiplier per value and a common shift amount

def write_matrix_to_header(matrix: list[list[str]], name: str, file: TextIO):
    file.write(f"const uint8_t {name}[32][8] = \n{{\n")
    for row in range(0,len(matrix),8):
        if row != 248:
            file.write("{" + ", ".join(f"0x{int(val,16):02X}" for val in matrix[row:row+8]) + "},\n")
        else:
            file.write("{" + ", ".join(f"0x{int(val, 16):02X}" for val in matrix[row:row + 8]) + "}\n")
    file.write("};\n\n")

def save_IAC_and_fine(IAC: list, fine: list):
    input("Please, backup IAC.h in the folders compile/sw/apps/libs/analog/inc and compile/sw/apps/network/inc before continuing, as they will be overwritten. Once done, press return.")
    input("Please, save the two last matrices printed on screen if necessary, press return to continue.")
    # Write the new IAC.h file
    with open("IAC.h", "w") as f:
        f.write("#ifndef __IAC_H__\n")
        f.write("#define __IAC_H__\n\n")
        f.write("// Can be python generated based on a csv\n")

        write_matrix_to_header(IAC, "IAC", f)
        write_matrix_to_header(fine, "REG_IFINE", f)

        f.write("#endif\n")

    print("'IAC.h' successfully generated")

    shutil.copyfile("IAC.h", "compile/sw/apps/libs/analog/inc/IAC.h")
    shutil.copyfile("IAC.h", "compile/sw/apps/network/inc/IAC.h")

def calibration_heatmap(node: MaupitiNode):
    IAC = []
    fine = []
    while True:
        try:
            value, coe = node.Calibration()
        except KeyboardInterrupt:
            if input("Program terminated, use the two last matrices as IAC and fine ? Y/n").lower() == "y":
                save_IAC_and_fine(IAC, fine)
            break
        except:
            value = np.zeros(256)
            coe = np.zeros(256)
        if any(value):
            print("matrix coefficient:\n")
            print(coe)
            IAC = fine
            fine = coe

# Function Initial Device Detect
def printBanner(node: MaupitiNode):
    print("Python Maupiti Test program\n")
    regs = node.ReadRegisters(IF_COMM["WHO_AM_I"], 1)
    print('Who Am I Register: 0x%0.2X ' % regs)


# Function Write Program
def Read_file():
    op = open("operation_i2c_hs","r")
    for i in tqdm.tqdm(op):
        if(i[0]=='S'):
            value = list()
            if(i[5]=='w'and i[6]=='r'and i[7]=='i'and i[8]=='t'and i[9]=='e'and i[10]=='h'):
                # print(i)
                addr = i[12] + i[13]
                addr = int(addr,16)
                data = i[15] + i[16]
                data = int(data,16)
                node.WriteRegisters(addr, data)
            if (i[5] == 'w' and i[6] == 'r' and i[7] == 'm' and i[8] == 'm' and i[9] == 'a' and i[10] == 'b'):
                # print(i)
                addr = i[12] + i[13]
                addr = int(addr, 16)
                for n in range(19,272,4):
                    data = i[n] + i[n+1]
                    data = int(data, 16)
                    value.append(data)
                node.WriteRegisters(addr, value)
            if(i[5]=='r'and i[6]=='e'and i[7]=='a'and i[8]=='d'and i[9]=='3'and i[10]=='h'):
                addr = i[12] + i[13]
                addr = int(addr,16)
                regs = node.ReadRegisters(addr, 1)
                # print('0x%0.2X' % regs)
            if(i[5]=='r'and i[6]=='d'and i[7]=='3'and i[8]=='w'and i[9]=='m'and i[10]=='a'):
                addr = i[12] + i[13]
                addr = int(addr,16)
                number = i[16] + i[17]
                num = int(number, 10)
                regs = node.ReadRegisters(addr, num)
                # for n in regs:
                    # print('0x%0.2X' % n)
    op.close()

def creatematrix(array):
    data = [array[i:i+8] for i in range(0, len(array), 8)]
    matrix_1 = np.matrix(data[:16]).transpose()
    matrix_2 = np.matrix(data[16:]).transpose()
    return np.vstack((matrix_1, matrix_2))

def read_and_process_data(node: MaupitiNode, min_pixel_covered, max_pixel_hand, scales, shift):
    """Read data from the sensor."""
    try:
        value, temp, result = node.ReadDSP()
        # DJP: added
        raw_value = value
        # value = [np.clip(value[i], min_pixel_covered[i], max_pixel_hand[i]) for i in range(len(value))]
        # value = [255 * ((i - min_pixel_covered[n]) / (max_pixel_hand[n] - min_pixel_covered[n])) for n, i in enumerate(value)]
        # V2: normalize then clip
        # value = [(i - min_pixel_covered[n]) / ((max_pixel_hand[n] - min_pixel_covered[n])/ 255) for n, i in enumerate(value)]
        # value = [np.clip(value[i], 0, 255) for i in range(len(value))]
        # V3: integers
        # print(raw_value)
        value = [(((i - min_pixel_covered[n]) * scales[n]) // 2**shift) for n, i in enumerate(value)]
        value = [np.clip(value[i], 0, 255) - 128 for i in range(len(value))]

    except Exception as e:
        print("EXCEPTION:", e)
        value = np.zeros(256)
        raw_value = np.zeros(256)
        temp = np.zeros(1)
        result = None
    return raw_value, value, temp, result

def classify_heatmap(node: MaupitiNode, min_pixel_covered, max_pixel_hand, scales, shift, model):
    plt.ion()
    figure, ax = plt.subplots(figsize=(8, 8))
    plt.title("HeatMap", fontsize=20)
    plt.xlabel("X-axis")
    plt.ylabel("Y-axis")

    while True:
        raw_value, value, temp, result = read_and_process_data(node, min_pixel_covered, max_pixel_hand, scales, shift)
        if any(value):
            matrix = creatematrix(value)
            # x = torch.tensor(2.0*(matrix / 255.0)).float().unsqueeze(0).unsqueeze(0)
            x = torch.tensor((matrix  + 128)/ 255.0).float().unsqueeze(0).unsqueeze(0)
            pred = torch.argmax(x)
            result = int(result, 16)
            ax.clear()

            # print(f"PREDICTED CLASS -----> PYTHON: {class_names[pred]:<10}, MAUPITI: {class_names[result]:<10}", end='\r')
            if result == 255:
                print('Training', temp, end='\r')
                ax.text(0, 16, "Training", fontsize=20, color='white', backgroundcolor='black')
            else:
                try:
                    print(f"PREDICTED CLASS -----> MAUPITI: {class_names[result]:<10}", end='\r')
                    ax.text(0, 16, class_names[result], fontsize=20, color='white', backgroundcolor='black')
                except IndexError:
                    print(result)

            ax.imshow(matrix, cmap='hot')
            # DJP: Change for smoother output
            # ax.imshow(matrix, cmap='hot', interpolation='bilinear')
            figure.canvas.draw()
            figure.canvas.flush_events()


def save_dataset(node: MaupitiNode, min_pixel_covered, max_pixel_hand):
    plt.ion()
    figure, ax = plt.subplots(figsize=(8, 8))
    plt.title("HeatMap", fontsize=20)
    plt.xlabel("X-axis")
    plt.ylabel("Y-axis")
    with open('./output.csv', mode='w', newline='') as file:
        writer = csv.writer(file)
        while True:
            raw_value, value, temp, result = read_and_process_data(node, min_pixel_covered, max_pixel_hand, scales, shift)
            if any(raw_value):
                writer.writerow(raw_value)
                matrix = creatematrix(value)
                ax.clear()
                ax.imshow(matrix, cmap='hot')
                figure.canvas.draw()
                figure.canvas.flush_events()
                file.flush()

def software_calibration(node: MaupitiNode):
    """Collect the data for software calibration."""

    input("Cover the sensor with the piece of metal and press return.")
    with open('./output_covered.csv', mode='w', newline='') as file:
        writer = csv.writer(file)
        for _ in tqdm.tqdm(range(100)):
            raw_value, value, temp, result = read_and_process_data(node, min_pixel_covered, max_pixel_hand, scales, shift)
            if any(raw_value):
                writer.writerow(raw_value)
                file.flush()

    input("Cover the sensor with your hand and press return")
    with open('./output_hand.csv', mode='w', newline='') as file:
        writer = csv.writer(file)
        for _ in tqdm.tqdm(range(100)):
            raw_value, value, temp, result = read_and_process_data(node, min_pixel_covered, max_pixel_hand, scales, shift)
            if any(raw_value):
                writer.writerow(raw_value)
                file.flush()

def latency(node: MaupitiNode):
    T0 = time.time()
    times = []
    for _ in tqdm.tqdm(range(10)):
        read_and_process_data(node, min_pixel_covered, max_pixel_hand, scales, shift)
        times.append(time.time() - T0)
        T0 = time.time()
    print(np.mean(times[1:]), "+/-", np.std(times[1:]))

if __name__ == "__main__":
    
    min_pixel_covered, max_pixel_hand, scales, shift = load_calibration()
    # Note: we don't print anything here anymore, unless you go inside the load_calibration function and uncomment a few lines.

    node = MaupitiNode(verboseLevel=VERBOSE_LEVEL, name="Maupiti", serialPort=com_addr)
    node.config()  # Disable Interactive mode
    node.Spi3Init()

    printBanner(node)
    node.CheckDeviceIdentity()

    model = torch.jit.load(model_name, map_location='cpu')

    program = input("Do you want to program ? (Y:n)").lower() == "y"
    # Reprogram the MCU.
    if program:
        Read_file()
        node.LowPowerEnable()
        time.sleep(0.1)
        node.ClockEnable()
        time.sleep(0.1)

    print('1) Inference')
    print('2) Collect Dataset')
    print('3) Calibrate IAC')
    print("4) Software calibration")
    print("5) Measure latency")

    action = input()
    while not action in ["1", "2", "3", "4", "5"]:
        print('Error, try again')
        action = input()

    node.MCUEnable()
    node.InitDSP()
    time.sleep(0.1)

    if action == '1':
        classify_heatmap(node, min_pixel_covered, max_pixel_hand, scales, shift, model)
    elif action == '2':
        save_dataset(node, min_pixel_covered, max_pixel_hand)
    elif action == '3':
        calibration_heatmap(node)
    elif action == '4':
        software_calibration(node)
    elif action == "5":
        latency(node)
    