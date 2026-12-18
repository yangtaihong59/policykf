#include "tusb.h"

/* TinyUSB example VID/PID for local bench use only; ROM DFU uses ST's own identifiers. */
static const tusb_desc_device_t device = {
    .bLength = sizeof(tusb_desc_device_t), .bDescriptorType = TUSB_DESC_DEVICE,
    .bcdUSB = 0x0200, .bDeviceClass = TUSB_CLASS_MISC,
    .bDeviceSubClass = MISC_SUBCLASS_COMMON, .bDeviceProtocol = MISC_PROTOCOL_IAD,
    .bMaxPacketSize0 = CFG_TUD_ENDPOINT0_SIZE,
    .idVendor = 0xcafe, .idProduct = 0x4001, .bcdDevice = 0x0200,
    .iManufacturer = 1, .iProduct = 2, .bNumConfigurations = 1,
};

static const uint8_t config[] = {
    TUD_CONFIG_DESCRIPTOR(1, 2, 0, TUD_CONFIG_DESC_LEN + TUD_CDC_DESC_LEN, 0, 500),
    TUD_CDC_DESCRIPTOR(0, 0, 0x81, 8, 0x02, 0x82, 64)
};

const uint8_t *tud_descriptor_device_cb(void)
{
    return (const uint8_t *)&device;
}

const uint8_t *tud_descriptor_configuration_cb(uint8_t index)
{
    return index == 0 ? config : NULL;
}

const uint16_t *tud_descriptor_string_cb(uint8_t index, uint16_t lang)
{
    (void)lang;
    static uint16_t buf[32];
    static const char *const labels[] = {"", "PolicyKF", "H743PRO CDC"};
    if (index >= sizeof labels / sizeof labels[0])
        return NULL;
    unsigned n = index ? strlen(labels[index]) : 1;
    for (unsigned i = 0; i < n; ++i)
        buf[1 + i] = index ? labels[index][i] : 0x0409;
    buf[0] = (TUSB_DESC_STRING << 8) | (2 + 2 * n);
    return buf;
}
