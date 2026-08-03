#include "utils.h"
#include "debug.h"
#include "dsp.h"
#include "analog.h"
#include "maupiti_nn_utils.h"
#include <stdint.h>
#include "ncm.h"


int8_t network(int8_t * BUFFER_A, int8_t * BUFFER_B);

int8_t BUFFER_A[${bufferA}] = {0};
int8_t BUFFER_B[${bufferB}] = {0};

int16_t MIN_VALUES[256] = {${min_values}};
int16_t SCALES[256] = {${scales}};
int8_t SHIFT = ${shift};

int8_t class;

/*int8_t BUFFER_A[1152] = {*/
    /*-63, -65, -71, -75, -90, -98, -91, -98, -102, -97, -88, -99, -85, -75, -72, -53, -66, -76, -68, -90, -99, -104, -112, -108, -106, -102, -90, -93, -84, -72, -64, -52, -74, -81, -78, -89, -102, -111, -120, -119, -100, -63, -60, -96, -95, -88, -86, -74, -83, -92, -79, -93, -103, -112, -121, -111, -91, -25, -4, -86, -90, -86, -81, -66, -85, -91, -81, -97, -97, -93, -83, -65, -42, -28, -26, -62, -81, -81, -75, -69, -86, -89, -94, -99, -88, -92, -91, -80, -61, -39, -33, -43, -47, -72, -72, -77, -96, -107, -97, -112, -121, -125, -128, -121, -84, -48, -45, -70, -72, -57, -80, -84, -105, -113, -111, -120, -126, -128, -127, -120, -78, -41, -40, -80, -89, -83, -92, -84, -106, -111, -117, -128, -119, -115, -115, -111, -64, -9, -13, -66, -88, -89, -85, -78, -112, -121, -128, -128, -124, -124, -120, -112, -59, 9, -7, -77, -96, -95, -84, -84, -117, -122, -128, -128, -128, -128, -128, -128, -76, -6, -36, -101, -106, -99, -98, -90, -128, -128, -128, -128, -128, -128, -128, -128, -86, -24, -76, -119, -117, -108, -117, -124, -117, -114, -123, -128, -128, -128, -128, -128, -78, -30, -99, -120, -119, -111, -104, -114, -113, -112, -122, -128, -128, -128, -125, -128, -77, -56, -115, -119, -116, -110, -107, -109, -110, -105, -114, -121, -119, -113, -113, -112, -81, -77, -109, -113, -111, -112, -93, -97, -91, -101, -111, -118, -107, -104, -104, -106, -97, -94, -110, -115, -110, -101, -82, -84,*/
/*};*/

int16_t collectedSamples = 0;

int main (){

    int ncol = 32; // numero fi colonne 8 per 8x8 32 per 16*x16
    int tobjects[8];
    uint8_t tambH;
    uint8_t tambM;
    uint8_t tambL;

#ifdef SIMULATION
	DebugTestStart();
	DebugTestEcho(0X01);
#endif

	/*-----------------Clear RAM------------------*/

	uint8_t ram_selected = 0;
	SelectRAMChannel(ram_selected);

	for (uint16_t n = 0; n < 342; n++)
	{
		ram_selected = 0;
		SelectRAMChannel(ram_selected);
		StoreData2Rams(0, n);
		ram_selected = 1;
		SelectRAMChannel(ram_selected);
		StoreData2Rams(0, n);
	}

	/*-----------------Settings------------------*/

	/*PD IGEN 1--> 0*/
    TurnOnIgen();

    /*Wait for IGEN Setup 200us*/
    Delay_us(200);
    SelectPhgenMode(PHGEN_MEAS_TAMB_TOBJ_PARALLEL);	

    /*Configure Averages*/
    uint8_t t_average=TOBJECT_AVG_8;
    uint8_t tavg=3-t_average;
    ConfigureAverages(t_average, TAMBIENT_AVG_8);

    /* Configure Registers */
    WriteRegister(SENS_CTRL2 , 0x18 );	//abilita i sensore 8x8 con corrente /8 1C sens 8- 18 sens 32 (sel vbe =11 ter tasic e tframe)
    WriteRegister(REG1_TRIM , 0xc ); //tasic (alfa 8 00  alfa 9 04 alfa 10 08 alfa 11 0c) Tframe (alfa 8 03  alfa 9 07 alfa 10 0b alfa 11 0f)
    WriteRegister(REG2_TRIM , 0x01);
    WriteRegister(ADC_TRIM, 0x0c); //guadagno (0xc) per camera 8 no lente

    //Enable EN_FINE
    WriteRegister(PD_CTRL, 0x0 );
    EnableFine();

    /*-----------------Read Matrix-----------------*/
    //Leave PD IGEN and Turn the Camera ON
    TurnOnCamera();	

    /*Enable all Analog Chains*/
    EnableAllAnalogChannels();

#ifdef SIMULATION
	DebugTestEcho(0X03);
#endif


	while(1)
	{
        for (int i=0; i <ncol; i++)
        {

            SelectSensor(i);
            SetIACArray(i);
            SetRegIfineArray(i);

            /*Start Measurements & Polling*/
            TriggerOneShot();

            /* Save Measuere */ 
            tambH=ReadRegister(T_AMB_H);
            tambM=ReadRegister(T_AMB_M);
            tambL=ReadRegister(T_AMB_L);

            ReadTobjects(tobjects);

            for (int j=0; j < 8 ; j++)
            {
                
                // prepare data for NN
                int imat = 8 * (i>>4) + j;
                int jmat = i % 16;
                int idx_buffer = (imat<<4) + jmat;
                int val = ((tobjects[j] - MIN_VALUES[(i*8) + j]) * SCALES[(i*8)+j]) >> SHIFT;
                BUFFER_A[idx_buffer] = (int8_t) (clip8(val) - 128);
            
                /*Store Data into RAM*/
                switch (j)
                    {
                    case 0:
                        StoreDataCalRams(tobjects[j]>>tavg, tambL, i * 8 + j);
                        break;
                    case 1:
                        StoreDataCalRams(tobjects[j]>>tavg, tambM, i * 8 + j);
                        break;
                    case 2:
                        StoreDataCalRams(tobjects[j]>>tavg, tambH, i * 8 + j);
                        break;
                    default:
                        StoreDataCalRams(tobjects[j]>>tavg, ReadRegister(IAC_CH0 + j), i * 8 + j);
                        break;
                    }
            }

        }


        int32_t *buffer = (int32_t*) network(BUFFER_A, BUFFER_B);

        // Train on the first 48 samples, excluding the first 16.
        collectedSamples++;
        accumulate(buffer);
        if(collectedSamples == 32) { // compute the prototype of the new class
            train(4, 5);
            
        }

        // classify the sample and write the class on the correct register

        class = classify(buffer);
        

        // use 4th byte of 1st pixel to write class label.
        // requires rewriting writing all 4 bytes (apparently)

        WriteRegister(RAM_0 + 0, ReadRegister(RAM_0 + 0));
        WriteRegister(RAM_0 + 1, ReadRegister(RAM_0 + 1));
        WriteRegister(RAM_0 + 2, ReadRegister(RAM_0 + 2));
        if (collectedSamples > 32) {
            WriteRegister(RAM_0 + 3, class);
        }
        else {
            WriteRegister(RAM_0 + 3, -1);
        }

		/*Switch RAM Banks after a complete matrix scan*/
		if (ram_selected == 1)
			ram_selected = 0;
		else
			ram_selected = 1;

		/*SWAP DATA RAM*/
		SelectRAMChannel(ram_selected); 

        // DJP: add polling for safety here.
        /*while(ReadRegister(SPARE1) != 1) {*/
            /*DebugTestEcho(ReadRegister(SPARE1));*/
        /*}*/
        /*WriteRegister(SPARE1, 0);*/

		/*GPIO CTRL FOR INT1*/
		Delay_us(200);
    	TurnOffInt1();
    	Delay_us(200);
    	TurnOnInt1();
    	Delay_us(200);

	}
    return 0;
}
