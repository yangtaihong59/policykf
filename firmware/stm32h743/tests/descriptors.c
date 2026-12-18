#include <assert.h>
#include "tusb.h"

/* Parse bytes returned by real firmware callbacks on the host without simulating the USB bus. */
int main(void)
{
    const tusb_desc_device_t *dev = (const void *)tud_descriptor_device_cb();
    assert(dev->bLength == 18 && dev->bNumConfigurations == 1);
    assert(dev->idVendor == 0xcafe && dev->idProduct == 0x4001);
    assert(dev->bMaxPacketSize0 == 64 && dev->bDeviceClass == 0xef);
    assert(tud_descriptor_string_cb(0, 0)[1] == 0x409);
    assert(tud_descriptor_string_cb(dev->iProduct, 0x409)[0] == 0x318);
    assert(!tud_descriptor_string_cb(99, 0));
    assert(!tud_descriptor_configuration_cb(1));
    const uint8_t *p = tud_descriptor_configuration_cb(0);
    unsigned total = p[2] | (p[3] << 8);
    assert(total == TUD_CONFIG_DESC_LEN + TUD_CDC_DESC_LEN && p[4] == 2);
    unsigned interfaces = 0, eps = 0;
    for (unsigned i = 0; i < total; i += p[i]) {
        assert(p[i] >= 2 && i + p[i] <= total);
        if (p[i + 1] == TUSB_DESC_INTERFACE) {
            assert(p[i + 2] == interfaces);
            assert(p[i + 5] == (interfaces ? TUSB_CLASS_CDC_DATA : TUSB_CLASS_CDC));
            ++interfaces;
        }
        if (p[i + 1] == TUSB_DESC_ENDPOINT) {
            const uint8_t address[] = {0x81, 2, 0x82};
            assert(eps < 3 && p[i + 2] == address[eps]);
            assert(p[i + 3] == (eps ? TUSB_XFER_BULK : TUSB_XFER_INTERRUPT));
            assert(p[i + 4] == (eps ? 64 : 8) && !p[i + 5]);
            ++eps;
        }
    }
    assert(interfaces == 2 && eps == 3);
    return 0;
}
