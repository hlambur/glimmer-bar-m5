#import <Foundation/Foundation.h>
#include <stdio.h>
int main(void) {
    @autoreleasepool {
        switch (NSProcessInfo.processInfo.thermalState) {
            case NSProcessInfoThermalStateNominal: puts("nominal"); break;
            case NSProcessInfoThermalStateFair: puts("fair"); break;
            case NSProcessInfoThermalStateSerious: puts("serious"); break;
            case NSProcessInfoThermalStateCritical: puts("critical"); break;
            default: return 1;
        }
    }
    return 0;
}
