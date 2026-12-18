/* Ethos-U dispatch. See wh_npu.h for the contract, the MEASURED dispatch floor, and the port
 * routing hazard.
 *
 * The init / PMU / invoke_async / STATUS-poll sequence and the ethosu_config_select() override are
 * lifted from a single-graph NPU runner that runs on this
 * board.
 */
#include <RTE_Components.h>
#include CMSIS_device_header

#include "wh_npu.h"
#include "wh_cache.h"
#include "wh_time.h"

#include "ethosu_driver.h"
#include "pmu_ethosu.h"

#ifdef E8_SAMPLE_MODE
#include "e8fw_internal.h"
#endif

/* Direct register reads. The runner polls STATUS rather than depending on the NPU IRQ being wired
 * up, and that is deliberate: it works in an SE-booted app, in a J-Link-injected image, and with
 * interrupts masked, which is how this image runs. */
#define NPU_REG(base, off) (*(volatile uint32_t *)((uintptr_t)(base) + (off)))
#define NPU_OFF_ID        0x00u
#define NPU_OFF_STATUS    0x04u
#define NPU_OFF_QBASE_LO  0x10u
#define NPU_OFF_QBASE_HI  0x14u
#define NPU_OFF_QREAD     0x18u
#define NPU_OFF_QCONFIG   0x1Cu
#define NPU_OFF_QSIZE     0x20u
#define NPU_OFF_CONFIG    0x28u   /* NOT 0x24. MEASURED on this board over SWD:
                                  *   0x49042024 = 0x00000001   (some other register)
                                  *   0x49042028 = 0x20000118   (the real CONFIG)
                                  * At 0x24 the product field (cfg>>28)&0xF read 0 instead of 2,
                                  * so the ETHOSU85 build rejected its own U85 and wh_npu_init
                                  * returned WH_NPU_E_INIT before ever calling ethosu_init.
                                  * The runner it came from uses 0x28. */
#define NPU_OFF_REGIONCFG 0x3Cu
#define NPU_OFF_CMD       0x08u   /* ethosu85_interface.h:71 NPU_REG_CMD                       */

/* CMD bits, from `struct cmd_r` (ethosu85_interface.h:3701). Only two of them are used here.
 * NPU_CMD_PWR_CLK is the clock_q_enable/power_q_enable pair the device layer preserves on every
 * CMD write (NPU_CMD_PWR_CLK_MASK in ethosu_device_u85.c:47); clobbering it would re-enable power
 * gating mid-run. */
#define NPU_CMD_PWR_CLK   0xCu
#define NPU_CMD_CLEAR_IRQ (1u << 1)

/* STATUS bit 1, `irq_raised` (ethosu85_interface.h:3536). Not in wh_npu.h, on purpose: that header
 * is frozen and publishes only the fault bits a caller must decode, and this one is an internal
 * handshake between begin() and end(). */
#define NPU_ST_IRQ        (1u << 1)

/* The completion flag is `irq_raised`, not `cmd_end_reached`, and that is the whole point.
 *
 * MEASURED on silicon: `cmd_end_reached` (STATUS bit 5) cannot be cleared by software.
 * ethosu_dev_handle_interrupt() (ethosu_device_u85.c:183) writes CMD.clear_irq and then *reads*
 * cmd_end_reached to classify the result, so the bit plainly survives the clear; only starting a
 * new command stream retires it. Polling on it therefore races the dispatch: invocation N+1's
 * poll begins microseconds after the CMD write, reads N's still-set cmd_end_reached, and returns
 * "done" with the PMU sampled mid-inference. That is a plausible wrong number, which is worse
 * than an error.
 *
 * `irq_raised` has the property the poll needs: software can clear it, so begin() can drive it to
 * 0 before the dispatch and end() can be certain that a 1 was raised by this invocation. */
static inline void npu_clear_irq(uintptr_t base)
{
    NPU_REG(base, NPU_OFF_CMD) = (NPU_REG(base, NPU_OFF_CMD) & NPU_CMD_PWR_CLK) | NPU_CMD_CLEAR_IRQ;
}

/* One image cannot drive both NPUs with this driver pack. Verified in the pack, not reasoned.
 *
 * ARM::ethos-u-core-driver 1.26.2 selects its device layer and its register-map header at compile
 * time from one macro:
 *   ethosu_interface.h  builds the include name as ethos<ETHOSU_ARCH>_interface.h
 *   the .pdsc gives "Generic U55" -> ethosu_device_u55_u65.c, "Generic U85" -> ethosu_device_u85.c
 * and each device layer refuses the other product outright:
 *   ethosu_device_u85.c:39,94     #define ETHOSU_PRODUCT_U85 2
 *                                 if (dev->reg->CONFIG.product != ETHOSU_PRODUCT_U85) return false
 *   ethosu_device_u55_u65.c:45,105  the same, against ETHOSU_PRODUCT_U55 0
 * CONFIG.product is bits [31:28] (ethosu85_interface.h struct config_r). Against this board's
 * MEASURED CONFIG registers -- U85 0x20000118 -> product 2, U55 0x00003008 -> product 0 -- the
 * U85-built driver rejects 0x400E1000 and the U55-built driver rejects 0x49042000.
 *
 * The cproject defines ETHOSU85 and pulls "Ethos-U Driver&Generic U85", so in the image this
 * kit ships wh_npu_init(WH_NPU_U55) cannot succeed. That is a pack constraint, not a silicon one:
 * A U55-targeted build of the same driver drives the U55 fine. Getting both into one
 * image needs the driver compiled twice into two namespaced objects, which is a build-system change
 * and is out of scope here.
 *
 * So the guard below runs the same product test the vendor does, one call earlier, for two reasons
 * the vendor path does not give us: the CONFIG word is captured for the host (a bare "init failed"
 * would read as a dead NPU block, which is the wrong half of the system to go debugging), and no
 * soft reset is issued to a block this build cannot legally program.
  */
#if defined(ETHOSU85)
#define WH_NPU_BUILT_PRODUCT 2
#elif defined(ETHOSU55)
#define WH_NPU_BUILT_PRODUCT 0
#elif defined(ETHOSU65)
#define WH_NPU_BUILT_PRODUCT 1
#else
#define WH_NPU_BUILT_PRODUCT (-1)   /* unknown build: do not second-guess the driver */
#endif
#define WH_NPU_CONFIG_PRODUCT(cfg) (((cfg) >> 28) & 0xFu)

/* The last CONFIG that failed the product test, so the caller can publish it. */
static uint32_t s_wrong_product_config;
uint32_t wh_npu_wrong_product_config(void) { return s_wrong_product_config; }

/* The poll guard. 100,000,000 iterations is what the runner used; at roughly 3 cycles an
 * iteration that is far longer than any Whisper graph. The MEASURED longest single kernel is
 * conv1_gemm at 1,444,920 NPU cycles. Hitting the bound means the NPU stopped, not that we were
 * impatient -- which is why it is reported as WH_NPU_E_TIMEOUT and never retried. */
#define WH_NPU_POLL_GUARD 100000000u

typedef struct {
    struct ethosu_driver drv;
    uint32_t base;
    uint8_t  up;
    uint8_t  inflight;
    uint8_t  pmu_on;
    uint64_t t0;              /* DWT at dispatch */
    int32_t  invoke_rc;
    /* totals */
    uint64_t tot_cycles, tot_macs, tot_wall;
    uint32_t n_invoke, n_fault;
} wh_npu_dev;

static wh_npu_dev s_dev[WH_NPU_COUNT];

/* Region -> AXI port map for the invocation in flight. One global because exactly one invocation
 * is dispatched at a time per device and the driver calls ethosu_config_select() synchronously
 * from inside ethosu_invoke_async(). Kept volatile so the compiler cannot hoist the store past
 * the call. */
static volatile uint32_t g_port_mask;

/* Overrides the driver's weak ethosu_config_select(). Returns the MEM_ATTR index for a region:
 *   0 = MEM_ATTR[0] = on-chip SRAM AXI port    (the default for everything)
 *   3 = MEM_ATTR[3] = EXT AXI port             (off-chip; Unproven on this silicon)    
 * The command stream arrives with index -1 and always stays on the SRAM port. See wh_npu.h. */
unsigned int ethosu_config_select(uint64_t address, int index)
{
    (void)address;
    if (index >= 0 && index < WH_NPU_MAX_REGIONS && ((g_port_mask >> index) & 1u)) return 3;
    return 0;
}

static uint32_t base_of(wh_npu_id_t id)
{
    return (id == WH_NPU_U85) ? WH_NPU_U85_BASE : WH_NPU_U55_BASE;
}

int wh_npu_probe(wh_npu_id_t id, uint32_t *id_reg, uint32_t *config_reg)
{
    if ((unsigned)id >= WH_NPU_COUNT) return WH_NPU_E_ARG;
    uint32_t b = base_of(id);
    uint32_t r = NPU_REG(b, NPU_OFF_ID);
    uint32_t c = NPU_REG(b, NPU_OFF_CONFIG);
    if (id_reg) *id_reg = r;
    if (config_reg) *config_reg = c;
    /* MEASURED on this board: U85 ID 0x20007001, U55 ID 0x10104201. All-zeroes or all-ones is an
     * unpopulated block or a bus that returned nothing. */
    if (r == 0u || r == 0xFFFFFFFFu) return WH_NPU_E_ABSENT;
    return WH_NPU_OK;
}

int wh_npu_init(wh_npu_id_t id)
{
    if ((unsigned)id >= WH_NPU_COUNT) return WH_NPU_E_ARG;
    wh_npu_dev *d = &s_dev[id];
    if (d->up) return WH_NPU_OK;

    d->base = base_of(id);

    /* Is this block even there, and is it the product this driver was built for? See the banner
     * above. Order matters: Absent (nothing answered) and E_INIT (answered, wrong product) are
     * different failures and a caller that conflates them looks for the wrong fault. */
    uint32_t id_reg = 0, cfg_reg = 0;
    int prc = wh_npu_probe(id, &id_reg, &cfg_reg);
    if (prc != WH_NPU_OK) return prc;
    if (WH_NPU_BUILT_PRODUCT >= 0 &&
        (int)WH_NPU_CONFIG_PRODUCT(cfg_reg) != WH_NPU_BUILT_PRODUCT) {
        s_wrong_product_config = cfg_reg;
        return WH_NPU_E_INIT;
    }

    int rc = ethosu_init(&d->drv, (void *)(uintptr_t)d->base, NULL, 0, /*secure=*/1, /*priv=*/1);
    if (rc) return WH_NPU_E_INIT;

    d->up       = 1;
    d->inflight = 0;
    d->pmu_on   = 1;
    d->tot_cycles = d->tot_macs = d->tot_wall = 0;
    d->n_invoke = d->n_fault = 0;

    ETHOSU_PMU_Enable(&d->drv);
    ETHOSU_PMU_Set_EVTYPER(&d->drv, 0, ETHOSU_PMU_NPU_ACTIVE);
    ETHOSU_PMU_Set_EVTYPER(&d->drv, 1, ETHOSU_PMU_MAC_ACTIVE);
    ETHOSU_PMU_CNTR_Enable(&d->drv,
                           ETHOSU_PMU_CCNT_Msk | ETHOSU_PMU_CNT1_Msk | ETHOSU_PMU_CNT2_Msk);
    return WH_NPU_OK;
}

void wh_npu_deinit(wh_npu_id_t id)
{
    if ((unsigned)id >= WH_NPU_COUNT) return;
    if (!s_dev[id].up) return;
    ethosu_deinit(&s_dev[id].drv);
    s_dev[id].up = 0;
}

void wh_npu_pmu_enable(wh_npu_id_t id, int on)
{
    if ((unsigned)id >= WH_NPU_COUNT || !s_dev[id].up) return;
    s_dev[id].pmu_on = on ? 1u : 0u;
    if (on) ETHOSU_PMU_Enable(&s_dev[id].drv);
    else    ETHOSU_PMU_Disable(&s_dev[id].drv);
}

void wh_npu_publish(const void *addr, uint32_t bytes) { wh_cache_clean(addr, bytes); }
void wh_npu_consume(const void *addr, uint32_t bytes) { wh_cache_invalidate(addr, bytes); }

int wh_npu_begin(wh_npu_id_t id, const wh_npu_model_t *model,
                 const wh_npu_region_t *regions, uint32_t n_regions)
{
    if ((unsigned)id >= WH_NPU_COUNT) return WH_NPU_E_ARG;
    wh_npu_dev *d = &s_dev[id];
    if (!d->up) return WH_NPU_E_INIT;
    if (d->inflight) return WH_NPU_E_BUSY;
    if (!model || !model->cms || model->cms_bytes == 0) return WH_NPU_E_ARG;
    if (n_regions > WH_NPU_MAX_REGIONS) return WH_NPU_E_ARG;
    if (n_regions && !regions) return WH_NPU_E_ARG;

    /* Flatten into the two arrays the driver wants. Stack-local and tiny; this is the whole of
     * the software dispatch path, which the 150 us budget counts on top of the
     * MEASURED 1,610-cycle hardware floor. */
    uint64_t base[WH_NPU_MAX_REGIONS];
    size_t   bsz[WH_NPU_MAX_REGIONS];
    uint32_t mask = 0;
    for (uint32_t i = 0; i < n_regions; i++) {
        base[i] = regions[i].addr;
        bsz[i]  = (size_t)regions[i].bytes;
        if (regions[i].port == WH_NPU_PORT_EXT) mask |= (1u << i);
    }
    g_port_mask = mask;

    if (d->pmu_on) {
        ETHOSU_PMU_CYCCNT_Reset(&d->drv);
        ETHOSU_PMU_EVCNTR_ALL_Reset(&d->drv);
    }

    /* Retire the previous invocation's IRQ so end()'s poll can only see one raised by this
     * dispatch. Also covers the first invocation after boot, where the SE may have left one set. */
    npu_clear_irq(d->base);

    d->t0 = wh_time_now();
    int rc = ethosu_invoke_async(&d->drv, model->cms, (int)model->cms_bytes,
                                 base, bsz, (int)n_regions, 0);
    d->invoke_rc = rc;
    if (rc) return WH_NPU_E_INVOKE;
    d->inflight = 1;
    return WH_NPU_OK;
}

int wh_npu_poll(wh_npu_id_t id)
{
    if ((unsigned)id >= WH_NPU_COUNT) return WH_NPU_E_ARG;
    wh_npu_dev *d = &s_dev[id];
    if (!d->up) return WH_NPU_E_INIT;
    if (!d->inflight) return 1;
    uint32_t s = NPU_REG(d->base, NPU_OFF_STATUS);
    if (s & WH_NPU_ST_FAULTS) return WH_NPU_E_FAULT;
    if (s & WH_NPU_ST_CMDEND) return 1;
    return 0;
}

int wh_npu_end(wh_npu_id_t id, wh_npu_perf_t *perf)
{
    if ((unsigned)id >= WH_NPU_COUNT) return WH_NPU_E_ARG;
    wh_npu_dev *d = &s_dev[id];
    if (!d->up) return WH_NPU_E_INIT;

    uint32_t s = NPU_REG(d->base, NPU_OFF_STATUS);
    uint32_t guard = 0;
    int timed_out = 0;
    while (!(s & (NPU_ST_IRQ | WH_NPU_ST_FAULTS))) {
        if (++guard >= WH_NPU_POLL_GUARD) { timed_out = 1; break; }
        s = NPU_REG(d->base, NPU_OFF_STATUS);
    }
    uint64_t t1 = wh_time_now();

    uint64_t cyc = 0;
    uint32_t npu_active = 0, mac_active = 0;
    if (d->pmu_on) {
        cyc        = ETHOSU_PMU_Get_CCNTR(&d->drv);
        npu_active = ETHOSU_PMU_Get_EVCNTR(&d->drv, 0);
        mac_active = ETHOSU_PMU_Get_EVCNTR(&d->drv, 1);
    }

    if (perf) {
        perf->cycles      = cyc;
        perf->npu_active  = npu_active;
        perf->mac_active  = mac_active;
        perf->status      = s;
        perf->qread       = NPU_REG(d->base, NPU_OFF_QREAD);
        perf->qbase_lo    = NPU_REG(d->base, NPU_OFF_QBASE_LO);
        perf->qbase_hi    = NPU_REG(d->base, NPU_OFF_QBASE_HI);
        perf->qsize       = NPU_REG(d->base, NPU_OFF_QSIZE);
        perf->qconfig     = NPU_REG(d->base, NPU_OFF_QCONFIG);
        perf->regioncfg   = NPU_REG(d->base, NPU_OFF_REGIONCFG);
        perf->rc          = d->invoke_rc;
        perf->wall_cycles = t1 - d->t0;
    }

    d->inflight = 0;
    d->n_invoke++;
#ifdef E8_SAMPLE_MODE
    e8fw_npu_record((uint32_t)cyc, npu_active, mac_active);
#endif
    d->tot_cycles += cyc;
    d->tot_macs   += mac_active;
    d->tot_wall   += (t1 - d->t0);

    /* Hand-roll what ethosu_irq_handler() + ethosu_wait() would have done, and nothing more.
     *
     * This runner polls STATUS instead of wiring the NPU IRQ (see the note at the top of the
     * file), so neither of those ever runs. But ethosu_invoke_async() still enforces the driver's
     * job state machine: ethosu_driver.c:641 refuses any dispatch unless job.state is
     * ETHOSU_JOB_IDLE, the invoke itself sets running (line 377), and the only thing that returns
     * it to idle is the static ethosu_reset_job() called from ethosu_wait() (line 611) -- which
     * blocks on a semaphore only the IRQ handler gives. So without the two lines below the driver
     * accepts exactly one invocation per boot and returns -1 for every one after it.
     *
     * The symptom on silicon: the first invocation runs clean (STATUS 0xFFFF0022, irq_raised +
     * cmd_end_reached, no fault bit) and the second comes back WH_NPU_E_INVOKE with 0 cycles and
     * the same stale STATUS. It is not a hardware, region or routing problem, and an FVP run,
     * which goes through the full driver API including ethosu_wait(), does not show it.
     *
     * Deliberately not copied from ethosu_wait(): the dcache invalidate (wh_eng_run's
     * maintain_before/after owns cache maintenance for the buffers it actually bound) and
     * ethosu_release_power() (it would drop power_request_counter to 0, so the next
     * ethosu_request_power() would soft-reset the NPU between every invocation -- re-running
     * AXI init and the security handshake for no benefit, on a part that is designed to take
     * back-to-back command streams). Leaving power requested keeps the counter monotonic; at
     * ~1,435 invocations per window it cannot approach the uint32 wrap in any real session.
     *
     * On every exit path, including the fault paths below: a fault that left job.state running
     * would turn one bad invocation into a permanently wedged NPU. */
    npu_clear_irq(d->base);
    d->drv.job.state = ETHOSU_JOB_IDLE;

    if (timed_out)                 { d->n_fault++; return WH_NPU_E_TIMEOUT; }
    if (s & WH_NPU_ST_FAULTS)      { d->n_fault++; return WH_NPU_E_FAULT; }
    if (!(s & WH_NPU_ST_CMDEND))   { d->n_fault++; return WH_NPU_E_FAULT; }
    return WH_NPU_OK;
}

int wh_npu_run(wh_npu_id_t id, const wh_npu_model_t *model,
               const wh_npu_region_t *regions, uint32_t n_regions, wh_npu_perf_t *perf)
{
    int rc = wh_npu_begin(id, model, regions, n_regions);
    if (rc != WH_NPU_OK) {
        if (perf) {
            perf->cycles = 0; perf->npu_active = 0; perf->mac_active = 0;
            perf->status = NPU_REG(base_of(id), NPU_OFF_STATUS);
            perf->qread = perf->qbase_lo = perf->qbase_hi = 0;
            perf->qsize = perf->qconfig = perf->regioncfg = 0;
            perf->rc = s_dev[id].invoke_rc;
            perf->wall_cycles = 0;
        }
        return rc;
    }
    return wh_npu_end(id, perf);
}

uint64_t wh_npu_total_cycles(wh_npu_id_t id)
{ return ((unsigned)id < WH_NPU_COUNT) ? s_dev[id].tot_cycles : 0; }
uint64_t wh_npu_total_macs(wh_npu_id_t id)
{ return ((unsigned)id < WH_NPU_COUNT) ? s_dev[id].tot_macs : 0; }
uint64_t wh_npu_total_wall(wh_npu_id_t id)
{ return ((unsigned)id < WH_NPU_COUNT) ? s_dev[id].tot_wall : 0; }
uint32_t wh_npu_invocations(wh_npu_id_t id)
{ return ((unsigned)id < WH_NPU_COUNT) ? s_dev[id].n_invoke : 0; }
uint32_t wh_npu_faults(wh_npu_id_t id)
{ return ((unsigned)id < WH_NPU_COUNT) ? s_dev[id].n_fault : 0; }

#ifdef E8_SAMPLE_MODE
/* The board support's NPU bring-up, called from board_init(): the Ethos-U85, as wh_npu_init() brings
 * it up for every run. */
int e8fw_npu_init(void)
{
    return wh_npu_init(WH_NPU_U85);
}
#endif
