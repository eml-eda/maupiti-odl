from __future__ import print_function
from src.inference.sensors_testharness import SensorModule

# ----------------------------------------------------------------
#                       BITMASK AND REGS
# ----------------------------------------------------------------

IF_COMM ={
    "WRITE_ADDR_LOW" : 0x00,
    "WRITE_ADDR_HIGH": 0x01,
    "WRITE_REGS"     : 0x02,
    "WRITE_RAM"      : 0X42,
    "READ_REGS"      : 0x02,
    "READ_RAM"       : 0X42,
    "WHO_AM_I"       : 0X0F
}

REG_MAP ={
    "INSTR_MEM"     : 0X00,
    "DATA_MEM"      : 0X40,
    "ANALOG"        : 0X81,
    "SYS_CTRL"      : 0X82,
    "DEBUG"         : 0X83,
}

ANALOG = {
    "CTRL1"	            : 0x00,
    "CTRL2"		        : 0x01,
    "GPIO_CTRL"		    : 0x02,
    "SENS_CTRL1"        : 0x03,
    "SENS_CTRL2"        : 0x04,
    "EN_CH"             : 0x05,
    "PD_CTRL"           : 0x06,
    "REG1_TRIM"		    : 0x07,
    "REG2_TRIM"		    : 0x08,
    "DEM_TRIM"		    : 0x09,
    "BGAP_TRIM"		    : 0x0A,
    "PTAT_TRIM"		    : 0x0B,
    "REGULATOR"         : 0x0C,
    "OSC_TRIM"			: 0x0D,
    "ADC_TRIM"			: 0x0E,
    "AVG_TRIM"          : 0x0F,
    "SPARE"	            : 0x11,
    "SPARE_D"		    : 0x12,
    "PH_SPARE"		    : 0x13,
    "SPARE_1"           : 0x16,
    "SPARE_2"           : 0x17,
    "IAC_CH0"           : 0x18,
    "IAC_CH1"           : 0x19,
    "IAC_CH2"		    : 0x1A,
    "IAC_CH3"		    : 0x1B,
    "IAC_CH4"		    : 0x1C,
    "IAC_CH5"		    : 0x1D,
    "IAC_CH6"		    : 0x1E,
    "IAC_CH7"           : 0x1F,
    "REG_I_FINE_CH0"    : 0x20,
    "REG_I_FINE_CH1"    : 0x21,
    "REG_I_FINE_CH2"	: 0x22,
    "REG_I_FINE_CH3"    : 0x23,
    "REG_I_FINE_CH4"	: 0x24,
    "REG_I_FINE_CH5"	: 0x25,
    "REG_I_FINE_CH6"	: 0x26,
    "REG_I_FINE_CH7"	: 0x27
}

SYS_CTRL = {
    "MCU_PROG"	            : 0x00,
    "XBAR_MUX"		        : 0x01,
    "FREQ_CTRL"		        : 0x02,
    "LOW_POWER"             : 0x03,
    "TEST_OTP"              : 0x04,
    "TEST_VCP1"             : 0x05,
    "TEST_VCP2"             : 0x06,
    "TEST_CTRL1"		    : 0x07,
    "TEST_CTRL2"		    : 0x08,
    "TEST_DAC"		        : 0x09,
    "TEST_STREAM"		    : 0x0A,
    "I2C_BYPASS"		    : 0x0B
}

DEBUG_CTRL = {
    "DEBUG_START"           : 0x00,
    "DEBUG_STOP"            : 0x01,
    "DEBUG_PASS"            : 0x02,
    "DEBUG_FAIL"            : 0x03,
    "DEBUG_ECHO"            : 0x04,
}

# ----------------------------------------------------------------
#                       SETTINGS_MAPS
# ----------------------------------------------------------------

class MaupitiNode(SensorModule):
    def __init__(self, name, serialPort=None, verboseLevel = 0, firmware=None, loadFirmware=False, printPoints=False, baudrate=230400):
        SensorModule.__init__(self, name, serialPort, verboseLevel, firmware, loadFirmware, printPoints, baudrate)
        self.verboseLevel = verboseLevel

    # ----------------------------------------------------------------
    # -------------------------APPLICATION----------------------------
    # ----------------------------------------------------------------
    def CheckDeviceIdentity(self):
        if (self.ReadRegisters(IF_COMM["WHO_AM_I"], 1) != 215):
            print("Device Not recognized!!")
            return 0
        else:
            print("Device Recognized (Maupiti)!!")
            return 1
    def ClockFrequency(self, frequency):
        self.WriteRegisters(IF_COMM["WRITE_ADDR_HIGH"],REG_MAP["SYS_CTRL"])
        self.WriteRegisters(IF_COMM["WRITE_ADDR_LOW"], SYS_CTRL["FREQ_CTRL"])
        self.WriteRegisters(IF_COMM["WRITE_REGS"], frequency )

    def ClockEnable(self):
        self.WriteRegisters(IF_COMM["WRITE_ADDR_HIGH"],REG_MAP["SYS_CTRL"])
        self.WriteRegisters(IF_COMM["WRITE_ADDR_LOW"], SYS_CTRL["MCU_PROG"])
        self.WriteRegisters(IF_COMM["WRITE_REGS"], 16 )

    def ClockDisable(self):
        self.WriteRegisters(IF_COMM["WRITE_ADDR_HIGH"],REG_MAP["SYS_CTRL"])
        self.WriteRegisters(IF_COMM["WRITE_ADDR_LOW"], SYS_CTRL["MCU_PROG"])
        self.WriteRegisters(IF_COMM["WRITE_REGS"], 1 )

    def LowPowerEnable(self):
        self.WriteRegisters(IF_COMM["WRITE_ADDR_HIGH"],REG_MAP["SYS_CTRL"])
        self.WriteRegisters(IF_COMM["WRITE_ADDR_LOW"], SYS_CTRL["LOW_POWER"])
        self.WriteRegisters(IF_COMM["WRITE_REGS"], 1 )

    def LowPowerDisable(self):
        self.WriteRegisters(IF_COMM["WRITE_ADDR_HIGH"],REG_MAP["SYS_CTRL"])
        self.WriteRegisters(IF_COMM["WRITE_ADDR_LOW"], SYS_CTRL["LOW_POWER"])
        self.WriteRegisters(IF_COMM["WRITE_REGS"], 0 )

    def MCUEnable(self):
        self.WriteRegisters(IF_COMM["WRITE_ADDR_HIGH"],REG_MAP["SYS_CTRL"])
        self.WriteRegisters(IF_COMM["WRITE_ADDR_LOW"], SYS_CTRL["MCU_PROG"])
        self.WriteRegisters(IF_COMM["WRITE_REGS"], 31 )

    def MCUDisable(self):
        self.WriteRegisters(IF_COMM["WRITE_ADDR_HIGH"],REG_MAP["SYS_CTRL"])
        self.WriteRegisters(IF_COMM["WRITE_ADDR_LOW"], SYS_CTRL["MCU_PROG"])
        self.WriteRegisters(IF_COMM["WRITE_REGS"], 16 )

    # DJP:
    def XBarMuxEnable(self):
        self.WriteRegisters(IF_COMM["WRITE_ADDR_HIGH"],REG_MAP["SYS_CTRL"])
        self.WriteRegisters(IF_COMM["WRITE_ADDR_LOW"], SYS_CTRL["XBAR_MUX"])
        self.WriteRegisters(IF_COMM["WRITE_REGS"], 1 )

    # DJP:
    def XBarMuxDisable(self):
        self.WriteRegisters(IF_COMM["WRITE_ADDR_HIGH"],REG_MAP["SYS_CTRL"])
        self.WriteRegisters(IF_COMM["WRITE_ADDR_LOW"], SYS_CTRL["XBAR_MUX"])
        self.WriteRegisters(IF_COMM["WRITE_REGS"], 0 )

    # DJP:
    def Spare1(self):
        self.WriteRegisters(IF_COMM["WRITE_ADDR_HIGH"],REG_MAP["ANALOG"])
        self.WriteRegisters(IF_COMM["WRITE_ADDR_LOW"], ANALOG["SPARE_1"])
        self.WriteRegisters(IF_COMM["WRITE_REGS"], 0x1)

    # DJP:
    def ExternalWrite(self):
        self.MCUDisable()
        self.XBarMuxEnable()
        self.Spare1()
        self.XBarMuxDisable()
        self.MCUEnable()

    # DJP:
    def ReadDebugEcho(self):
        self.WriteRegisters(IF_COMM["WRITE_ADDR_HIGH"], REG_MAP["DEBUG"])
        self.WriteRegisters(IF_COMM["WRITE_ADDR_LOW"], DEBUG_CTRL["DEBUG_ECHO"])
        return self.ReadRegisters(IF_COMM["READ_REGS"], 1)

    def ReadDataMem(self):
        data = list ()
        for addr_high in range(64,128):
            self.WriteRegisters(IF_COMM["WRITE_ADDR_HIGH"], addr_high)
            for addr_low in range(0, 193,64):
                self.WriteRegisters(IF_COMM["WRITE_ADDR_LOW"], addr_low)
                print('0x%0.2X' % addr_high+'%0.2X' % addr_low+'\n')
                print(self.ReadRegisters(IF_COMM["READ_RAM"], 64))

    def ReadInstrMem(self):
        data = list ()
        for addr_high in range(0,64):
            self.WriteRegisters(IF_COMM["WRITE_ADDR_HIGH"], addr_high)
            for addr_low in range(0, 193,64):
                self.WriteRegisters(IF_COMM["WRITE_ADDR_LOW"], addr_low)
                print('0x%0.2X' % addr_high+'%0.2X' % addr_low+'\n')
                print(self.ReadRegisters(IF_COMM["READ_RAM"], 64))

    def BootOTP(self):
        self.WriteRegisters(IF_COMM["WRITE_ADDR_HIGH"], REG_MAP["SYS_CTRL"])
        self.WriteRegisters(IF_COMM["WRITE_ADDR_LOW"], SYS_CTRL["XBAR_MUX"])
        self.WriteRegisters(IF_COMM["WRITE_REGS"], 1)
        self.WriteRegisters(IF_COMM["WRITE_ADDR_HIGH"], REG_MAP["ANALOG"])
        self.WriteRegisters(IF_COMM["WRITE_ADDR_LOW"], ANALOG["PD_CTRL"])
        self.WriteRegisters(IF_COMM["WRITE_REGS"], 15)
        self.WriteRegisters(IF_COMM["WRITE_ADDR_HIGH"], REG_MAP["SYS_CTRL"])
        self.WriteRegisters(IF_COMM["WRITE_ADDR_LOW"], SYS_CTRL["XBAR_MUX"])
        self.WriteRegisters(IF_COMM["WRITE_REGS"], 0)
        self.LowPowerEnable()
        self.ClockEnable()
        self.WriteRegisters(IF_COMM["WRITE_ADDR_HIGH"], REG_MAP["SYS_CTRL"])
        self.WriteRegisters(IF_COMM["WRITE_ADDR_LOW"], SYS_CTRL["MCU_PROG"])
        self.WriteRegisters(IF_COMM["WRITE_REGS"], 80)
    # ----------------------------------------------------------------
    # -------------------------DSP------------------------------------
    # ----------------------------------------------------------------

    def InitDSP(self):
        self.INT1Init()

    def ReadDSP(self):
        # DJP: addition to read the class result
        # self.WriteRegisters(IF_COMM["WRITE_ADDR_HIGH"], REG_MAP["DEBUG"])
        # self.WriteRegisters(IF_COMM["WRITE_ADDR_LOW"], DEBUG_CTRL["DEBUG_ECHO"])
        # result = self.ReadRegisters(IF_COMM["READ_REGS"], 1)

        max_unsigned = 2 ** 24
        max_signed = 2 ** (24 - 1)
        matrix_tobj = list()
        matrix_tamb = list()
        tobj = list()
        tamb = list()
        value = self.ReadINT1()
        value = value.replace('0x','')
        new = value.split(',')
        first_flag = True
        # print()
        # print()
        if(len(new)==1024):
            for i in range(0, len(new), 4):
                # pixel = ''
                # for s in new[i:i + 4][::-1]:
                    # pixel += s
                # print(pixel)
                pixel = ''
                for s in new[i:i + 3][::-1]:
                    pixel += s
                tobj.append(pixel)
            temp = ''
            for s in new[0: 12][::-4]:
                temp += s
            if first_flag:
                first_flag = False
                result = new[3]
            if temp !=0:
                tamb.append(temp)
            for i in tobj:
                i = int(i,16)
                if i >= max_signed:
                    matrix_tobj.append(i- max_unsigned)
                else:
                    matrix_tobj.append(i)
            for i in tamb:
                matrix_tamb.append(int(i,16))
            return matrix_tobj, matrix_tamb, result

    # ----------------------------------------------------------------
    # -------------------------TEST-----------------------------------
    # ----------------------------------------------------------------

    def Calibration(self):
        max_unsigned = 2 ** 24
        max_signed = 2 ** (24 - 1)
        matrix_tobj = list()
        matrix_coe = list()
        tobj = list()
        coe = list()
        value = self.ReadINT1()
        value = value.replace('0x','')
        new = value.split(',')
        if(len(new)==1024):
            for i in range(0, len(new), 4):
                pixel = ''
                for s in new[i:i + 3][::-1]:
                    pixel += s
                tobj.append(pixel)
            for i in range(0, len(new), 4):
                temp = ''
                for s in new[i: i+4][::-4]:
                    temp += s
                coe.append(temp)
            for i in tobj:
                i = int(i,16)
                if i >= max_signed:
                    matrix_tobj.append(i - max_unsigned)
                else:
                    matrix_tobj.append(i)
            for i in coe:
                matrix_coe.append(i)
            return matrix_tobj,matrix_coe

    def TestTREF(self):
        self.WriteRegisters(IF_COMM["WRITE_ADDR_HIGH"],REG_MAP["SYS_CTRL"])
        self.WriteRegisters(IF_COMM["WRITE_ADDR_LOW"], SYS_CTRL["TEST_CTRL1"])
        self.WriteRegisters(IF_COMM["WRITE_REGS"], 16 )

    # ----------------------------------------------------------------
    # -------------------------TRIMMING PROCS--------------------------
    # ----------------------------------------------------------------


    # ----------------------------------------------------------------
    # -------------------------OTP COMMANDS---------------------------
    # ----------------------------------------------------------------

