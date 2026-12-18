/* Boring_TECH H743VIT6 PRO, RM0433. Startup sequence is in startup.S and local power.S. */
#include "stm32h7xx.h"
#include "protocol.h"
#include "tusb.h"

uint32_t SystemCoreClock = 480000000u;

/* DTCM bypasses D-cache and sits outside .bss and the stack; used only across a single software system reset. */
#define GO_RESET 0x474f5253u
static volatile struct {
    uint32_t request, request_inv;
    uint32_t guard, guard_inv;
} boot __attribute__((section(".noinit"), aligned(8)));

extern void boot_fault(unsigned code) __attribute__((noreturn));

static void stop_interrupts(void)
{
    __disable_irq();
    SysTick->CTRL = SysTick->LOAD = SysTick->VAL = 0;
    SCB->ICSR = SCB_ICSR_PENDSTCLR_Msk | SCB_ICSR_PENDSVCLR_Msk;
    for (unsigned i = 0; i <= (SCnSCB->ICTR & 15u); ++i) {
        NVIC->ICER[i] = UINT32_MAX;
        NVIC->ICPR[i] = UINT32_MAX;
    }
    __DSB();
    __ISB();
}

/* Tail-called from power_on. VTOR, FPU, .data, and .bss are not yet initialized; use only registers, stack, and .noinit.
 * RM0433: Flash reset boots from HSI with PLL, USB, and caches disabled. RSR accumulates old flags,
 * so PINRSTF/PORRSTF alone cannot rule out button entry into ROM followed by GO. */
void early_boot(void)
{
    uint32_t rsr = RCC->RSR;
    uint32_t vtor = SCB->VTOR;
    uint32_t cause = rsr & (RCC_RSR_PINRSTF | RCC_RSR_PORRSTF | RCC_RSR_SFTRSTF |
                            RCC_RSR_BORRSTF | RCC_RSR_IWDG1RSTF | RCC_RSR_WWDG1RSTF |
                            RCC_RSR_LPWRRSTF);
    bool from_rom = (vtor != 0 && vtor != FLASH_BASE)
        || (RCC->CFGR & RCC_CFGR_SWS) != RCC_CFGR_SWS_HSI
        || (RCC->CR & (RCC_CR_PLL1ON | RCC_CR_PLL2ON | RCC_CR_PLL3ON |
                       RCC_CR_HSEON | RCC_CR_HSI48ON))
        || (RCC->AHB1ENR & (RCC_AHB1ENR_USB2OTGFSEN | RCC_AHB1ENR_USB1OTGHSEN))
        || (SCB->CCR & (SCB_CCR_IC_Msk | SCB_CCR_DC_Msk))
        || (SysTick->CTRL & SysTick_CTRL_ENABLE_Msk) || __get_IPSR()
        || !cause;
    stop_interrupts();
    bool soft = (rsr & RCC_RSR_SFTRSTF) && !(rsr & RCC_RSR_PORRSTF);
    bool jump = soft && requested(boot.request, boot.request_inv);
    /* Do not reset again even if reset cause flags were lost; never jump back to ROM without evidence of a software reset. */
    bool retried = (soft || !cause) && boot.guard == GO_RESET && boot.guard_inv == ~GO_RESET;
    boot.request = boot.request_inv = 0;
    boot.guard = boot.guard_inv = 0;
    RCC->RSR |= RCC_RSR_RMVF;
    if (!jump) {
        if (from_rom && !retried) {
            RCC->AHB1RSTR |= RCC_AHB1RSTR_USB2OTGFSRST;
            RCC->AHB1ENR &= ~RCC_AHB1ENR_USB2OTGFSEN;
            boot.guard = GO_RESET;
            boot.guard_inv = ~GO_RESET;
            __DSB();
            NVIC_SystemReset();
        }
        return;
    }

    /* AN2606 H74xxx/75xxx. Do not touch the C stack after switching MSP. */
    const uint32_t rom = 0x1ff09800u;
    SCB->VTOR = rom;
    SCB->CPACR = 0;
    __set_BASEPRI(0);
    __set_FAULTMASK(0);
    __set_CONTROL(0);
    __DSB();
    __ISB();
    __asm__ volatile(
        "ldr r1, [%0]\n"
        "ldr r2, [%0, #4]\n"
        "msr msp, r1\n"
        "cpsie i\n"
        "bx r2" :: "r"(rom) : "r1", "r2", "memory");
    __builtin_unreachable();
}

/* Loop limit independent of unconfigured TIM2, DWT, and SysTick. */
static void wait_bits(volatile uint32_t *reg, uint32_t mask, uint32_t value, unsigned code)
{
    for (unsigned i = 0; i < 16000000u; ++i)
        if ((*reg & mask) == value)
            return;
    boot_fault(code);
}

static void clocks(void)
{
    /* Switch back to HSI before modifying PLL and HSEBYP. */
    RCC->CR |= RCC_CR_HSION;
    wait_bits(&RCC->CR, RCC_CR_HSIRDY, RCC_CR_HSIRDY, 1);
    RCC->CFGR = RCC_CFGR_SW_HSI;
    wait_bits(&RCC->CFGR, RCC_CFGR_SWS, RCC_CFGR_SWS_HSI, 7);
    RCC->CR &= ~(RCC_CR_PLL1ON | RCC_CR_PLL2ON | RCC_CR_PLL3ON);
    wait_bits(&RCC->CR, RCC_CR_PLL1RDY | RCC_CR_PLL2RDY | RCC_CR_PLL3RDY, 0, 8);
    RCC->CR &= ~RCC_CR_HSEON;
    wait_bits(&RCC->CR, RCC_CR_HSERDY, 0, 9);
    RCC->CR &= ~RCC_CR_HSEBYP;

    RCC->APB4ENR |= RCC_APB4ENR_SYSCFGEN;
    (void)RCC->APB4ENR;
    PWR->D3CR |= PWR_D3CR_VOS;
    wait_bits(&PWR->D3CR, PWR_D3CR_VOSRDY, PWR_D3CR_VOSRDY, 2);
    SYSCFG->PWRCR |= SYSCFG_PWRCR_ODEN;
    (void)SYSCFG->PWRCR;
    wait_bits(&PWR->D3CR, PWR_D3CR_VOSRDY, PWR_D3CR_VOSRDY, 10);
    FLASH->ACR = 0x24u; /* WRHIGHFREQ=2, LATENCY=4 */
    wait_bits(&FLASH->ACR, 0x3fu, 0x24u, 11);

    RCC->CR |= RCC_CR_HSEON;
    wait_bits(&RCC->CR, RCC_CR_HSERDY, RCC_CR_HSERDY, 3);
    /* Crystal 25 / 5 * 192 = 960 MHz; P /2 for CPU, Q /20 for USB. */
    RCC->PLLCKSELR = RCC_PLLCKSELR_PLLSRC_HSE | (5u << RCC_PLLCKSELR_DIVM1_Pos);
    RCC->PLLCFGR = RCC_PLLCFGR_DIVP1EN | RCC_PLLCFGR_DIVQ1EN | RCC_PLLCFGR_PLL1RGE_2;
    RCC->PLL1DIVR = 191u | (1u << RCC_PLL1DIVR_P1_Pos) |
                    (19u << RCC_PLL1DIVR_Q1_Pos) | (1u << RCC_PLL1DIVR_R1_Pos);
    RCC->CR |= RCC_CR_PLL1ON;
    wait_bits(&RCC->CR, RCC_CR_PLL1RDY, RCC_CR_PLL1RDY, 4);
    RCC->D1CFGR = RCC_D1CFGR_HPRE_DIV2 | RCC_D1CFGR_D1PPRE_DIV2;
    RCC->D2CFGR = RCC_D2CFGR_D2PPRE1_DIV2 | RCC_D2CFGR_D2PPRE2_DIV2;
    RCC->D3CFGR = RCC_D3CFGR_D3PPRE_DIV2;
    RCC->CFGR = RCC_CFGR_SW_PLL1;
    wait_bits(&RCC->CFGR, RCC_CFGR_SWS, RCC_CFGR_SWS_PLL1, 5);
}

void board_init(void)
{
    /* Do not attempt VOS0 on older silicon revisions; verify part, revision, and supply on hardware first. */
    if ((DBGMCU->IDCODE & 0xffff0fffu) != 0x20030450u)
        boot_fault(6);
    RCC->AHB1RSTR |= RCC_AHB1RSTR_USB2OTGFSRST;
    RCC->AHB1ENR &= ~RCC_AHB1ENR_USB2OTGFSEN;
    RCC->APB2RSTR |= RCC_APB2RSTR_USART1RST;
    RCC->APB1LRSTR |= RCC_APB1LRSTR_TIM2RST;
    RCC->APB1LRSTR &= ~RCC_APB1LRSTR_TIM2RST;
    clocks();
    SCB_EnableICache();
    SCB_EnableDCache();
    RCC->AHB4ENR |= RCC_AHB4ENR_GPIOCEN | RCC_AHB4ENR_GPIOAEN;
    (void)RCC->AHB4ENR;
    GPIOC->BSRR = 1u; /* D2: high (off) during timing, low (on) after completion */
    GPIOC->MODER = (GPIOC->MODER & ~3u) | 1u;
    RCC->APB1LENR |= RCC_APB1LENR_TIM2EN;
    (void)RCC->APB1LENR;
    TIM2->PSC = 239;
    TIM2->ARR = UINT32_MAX;
    TIM2->EGR = TIM_EGR_UG;
    TIM2->CR1 = TIM_CR1_CEN;
    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
    DWT->LAR = 0xc5acce55u;
    DWT->CYCCNT = 0;
    DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
    __DSB();
    __ISB();
}

uint32_t tusb_time_millis_api(void)
{
    return TIM2->CNT / 1000u;
}

static void uart_mirror(const char *data, unsigned len)
{
    RCC->D2CCIP2R &= ~RCC_D2CCIP2R_USART16SEL; /* PCLK2 */
    RCC->APB2RSTR &= ~RCC_APB2RSTR_USART1RST;
    RCC->APB2ENR |= RCC_APB2ENR_USART1EN;
    (void)RCC->APB2ENR;
    GPIOA->AFR[1] = (GPIOA->AFR[1] & ~0xff0u) | 0x770u;
    GPIOA->PUPDR = (GPIOA->PUPDR & ~(15u << 18)) | (1u << 20);
    GPIOA->MODER = (GPIOA->MODER & ~(15u << 18)) | (10u << 18);
    USART1->BRR = (120000000u + 57600u) / 115200u;
    USART1->CR1 = USART_CR1_TE | USART_CR1_RE | USART_CR1_UE;
    for (unsigned i = 0; i < len; ++i) {
        while (!(USART1->ISR & USART_ISR_TXE_TXFNF)) {}
        USART1->TDR = data[i];
    }
    while (!(USART1->ISR & USART_ISR_TC)) {}
}

static bool usb_init(void)
{
    /* PA11/12 AF10; PA9/10 reserved for USART. Bus-powered, TinyUSB forces B-session valid. */
    GPIOA->AFR[1] = (GPIOA->AFR[1] & ~(255u << 12)) | (0xaau << 12);
    GPIOA->PUPDR &= ~(15u << 22);
    GPIOA->OSPEEDR |= 15u << 22;
    GPIOA->MODER = (GPIOA->MODER & ~(15u << 22)) | (10u << 22);
    PWR->CR3 |= PWR_CR3_USB33DEN;
    uint32_t start = TIM2->CNT;
    while (!(PWR->CR3 & PWR_CR3_USB33RDY))
        if (TIM2->CNT - start > 100000u) return false;
    RCC->D2CCIP2R = (RCC->D2CCIP2R & ~RCC_D2CCIP2R_USBSEL) | RCC_D2CCIP2R_USBSEL_0;
    RCC->AHB1RSTR &= ~RCC_AHB1RSTR_USB2OTGFSRST;
    RCC->AHB1ENR |= RCC_AHB1ENR_USB2OTGFSEN;
    (void)RCC->AHB1ENR;
    USB_OTG_FS->GCCFG &= ~USB_OTG_GCCFG_VBDEN;
    return tusb_init();
}

static void reboot_dfu(bool usb)
{
    if (usb) {
        /* Allow the host time to drain its write queue and close CDC control lines. */
        uint32_t drain = TIM2->CNT;
        while (TIM2->CNT - drain < 100000u) {
            tud_int_handler(0);
            tud_task_ext(0, false);
        }
        tud_disconnect();
    }
    uint32_t start = TIM2->CNT;
    while (TIM2->CNT - start < 250000u) {}
    stop_interrupts();
    boot.request = ROM_REQUEST;
    boot.request_inv = ~ROM_REQUEST;
    __DSB();
    NVIC_SystemReset();
}

void publish(const char *data, unsigned len)
{
    GPIOC->BSRR = 1u << 16;
    uart_mirror(data, len);
    bool usb = usb_init();
    parser_t uart = {0}, cdc = {0};
    unsigned sent = len;
    for (;;) {
        if (USART1->ISR & USART_ISR_ORE)
            USART1->ICR = USART_ICR_ORECF;
        if ((USART1->ISR & USART_ISR_RXNE_RXFNE) &&
            feed(&uart, USART1->RDR) == ENTER_DFU)
            reboot_dfu(usb);
        if (!usb)
            continue;
        /* PRIMASK stays 1; manually pump DWC2 and device queues with no async callbacks. */
        tud_int_handler(0);
        tud_task_ext(0, false);
        if (!tud_ready()) {
            cdc.length = 0;
            sent = len;
            continue;
        }
        while (tud_cdc_available()) {
            command_t cmd = feed(&cdc, tud_cdc_read_char());
            if (cmd == ENTER_DFU)
                reboot_dfu(true);
            if (cmd == READ_CSV && sent == len)
                sent = 0;
        }
        if (sent < len) {
            /* TinyUSB TX FIFO may overwrite old bytes while DTR is still deasserted. */
            unsigned free = tud_cdc_write_available();
            unsigned chunk = len - sent < free ? len - sent : free;
            if (chunk)
                sent += tud_cdc_write(data + sent, chunk);
            tud_cdc_write_flush();
        }
    }
}
