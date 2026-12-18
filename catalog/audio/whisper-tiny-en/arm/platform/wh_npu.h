/* Ethos-U dispatch: the Ethos-U85-256 (global) and the two core-local Ethos-U55-256.
 *
 * FROZEN INTERFACE. Every NPU invocation in this kit goes through wh_npu_run() or the
 * begin/poll/end triple. Nothing else may touch 0x49042000 or 0x400E1000.
 *
 * Lifted from a working single-graph NPU runner for this board: the ethosu_init / PMU /
 * invoke_async / STATUS-poll sequence and the ethosu_config_select() port routing are that file's,
 * unchanged in substance. The difference is that this is a callable library instead of a main(),
 * because the Whisper pipeline issues 3-5 invocations per decoded token instead of one per boot.
 *
 * The latency budget this API must not spend
 * MEASURED per-invocation floor on the U85: 1,610 cycles = 4.03 us. Two different graphs
 * (lin:32x32 and lin:64x64, 4x the arithmetic) both cost exactly 1,610 -- so 1,610 is dispatch,
 * not compute. The U55's floor is 1,465. The design risk is that the *software* path on
 * top of that has to stay small: the budget for the total is 150 us.
 *
 * So wh_npu_begin() does the minimum: copy the caller's regions into the two flat arrays the
 * driver wants, publish the port mask, call ethosu_invoke_async(). No allocation, no search, no
 * driver re-init, no PMU programming unless the PMU is on. wh_npu_pmu_enable(0) exists
 * so a production decode loop can stop paying for six PMU register writes per invocation once the
 * numbers have been taken.
 *
 * Port routing, the one thing that silently destroys a run
 * The U85 has two AXI master ports. ethosu_config_u85.h's defaults select the EXT port for both
 * the command stream (NPU_QCONFIG 2) and region 0 (NPU_REGIONCFG_0 3), because the vendor assumes
 * weights live off-chip. Pointing the EXT port at an on-chip SRAM address gives an NPU bus fault,
 * which arrives as STATUS bit 2 (ST_BUS) and looks like a broken command stream.
 *
 * The runner therefore overrides the weak ethosu_config_select() to return 0 (MEM_ATTR[0] = SRAM
 * port) for everything. This file keeps that override and makes it per-region: a region tagged
 * WH_NPU_PORT_EXT gets MEM_ATTR[3] = the EXT AXI port. The command stream always stays on the
 * SRAM port.
 *
 * Whether the EXT port actually decodes 0xA0000000 on this silicon is unproven. The one attempt
 * hung in ospi_send_polling+0x97 -- and that was a false negative about the NPU, because the
 * attempt used a J-Link-injected image and OSPI0's serial clock is provisioned only on the
 * Secure-Enclave boot path. Nothing in the pipeline may depend on the answer: the
 * default for every region is WH_NPU_PORT_SRAM, and weights arrive by DMA (wh_mem.h section 3).
 * WH_NPU_PORT_EXT exists so the A/B experiment is a parameter and not a rebuild.
 *
 * Arena counting
 * Under Vela's Sram_Only memory mode the compiler prints "Changing const_mem_area from Sram to
 * OnChipFlash" and reports constants under "On-chip Flash", not under "Total SRAM used". Reading
 * only the latter under-counts the arena by exactly that amount. wh_graph_desc.arena_bytes
 * (app/wh_model.h) is defined as SRAM + On-chip Flash and the host packer asserts it.
 */
#ifndef WH_NPU_H
#define WH_NPU_H

#include <stdint.h>

/* Devices. Both bases confirmed on silicon by reading their ID registers. */
#define WH_NPU_U85_BASE  0x49042000u   /* "NPU_HG", global. ID 0x20007001, CONFIG 0x20000118 */
#define WH_NPU_U55_BASE  0x400E1000u   /* "NPU_HP", core-local. ID 0x10104201, CONFIG 0x00003008 */

typedef enum {
    WH_NPU_U85   = 0,   /* use this one. MEASURED 1.27x GEMM / 1.91x matvec / 2.27x softmax vs U55 */
    WH_NPU_U55   = 1,   /* core-local; available for the FFN/QKVO offload (WH_ENG_C_U55_OFFLOAD) */
    WH_NPU_COUNT = 2
} wh_npu_id_t;

/* MEASURED per-invocation floors, in NPU cycles. Published here so a caller can subtract them
 * rather than re-deriving them, and so a regression is visible against a named constant. */
#define WH_NPU_U85_DISPATCH_FLOOR_CYC  1610u
#define WH_NPU_U55_DISPATCH_FLOOR_CYC  1465u

/* MEASURED SRAM read rates, bytes per NPU cycle. Fitted over three decades of graph size; the fit
 * predicts the measured points exactly. Use for [PROJ] scheduling, never as a measurement. */
#define WH_NPU_U85_SRAM_B_PER_CYC  15.67f   /* = 6.27 GB/s at 400 MHz */
#define WH_NPU_U55_SRAM_B_PER_CYC   7.63f   /* = 3.05 GB/s            */

/* Regions */
#define WH_NPU_MAX_REGIONS 8              /* the driver's base_addr[] depth */

typedef enum {
    WH_NPU_PORT_SRAM = 0,   /* MEM_ATTR[0], the on-chip AXI port. THE DEFAULT.                  */
    WH_NPU_PORT_EXT  = 1    /* MEM_ATTR[3], the EXT AXI port. UNPROVEN on this silicon.         */
} wh_npu_port_t;

typedef struct {
    uint64_t addr;    /* base address the command stream's region index resolves against        */
    uint32_t bytes;   /* size, so the driver can range-check                                    */
    uint8_t  port;    /* wh_npu_port_t                                                          */
    uint8_t  _pad[3];
} wh_npu_region_t;

/* A model = one Vela command stream. Filled from a wh_graph_desc (app/wh_model.h), or by hand for
 * a bring-up probe.
  */
typedef struct {
    const void *cms;        /* the COP1-WRAPPED Vela command stream, not the raw inner stream.
                             * ethosu_invoke_async() unwraps it; the driver's programmed QBASE and
                             * QSIZE come back in wh_npu_perf_t so the unwrap is checkable.      */
    uint32_t    cms_bytes;
    uint32_t    nn_macs;    /* Vela's reported MAC count. 0 if unknown.                          */
    const char *name;       /* for log lines only; may be NULL                                   */
} wh_npu_model_t;

/* What one invocation cost. Every field is read off hardware; nothing here is computed. */
typedef struct {
    uint64_t cycles;       /* NPU PMU CCNT across the invocation                                */
    uint32_t npu_active;   /* PMU event 0 = ETHOSU_PMU_NPU_ACTIVE                               */
    uint32_t mac_active;   /* PMU event 1 = ETHOSU_PMU_MAC_ACTIVE. MAC/cyc = this / cycles.     */
    uint32_t status;       /* final STATUS. Bits below.                                         */
    uint32_t qread;        /* == QSIZE on success                                               */
    uint32_t qbase_lo, qbase_hi, qsize, qconfig, regioncfg;
    int32_t  rc;           /* ethosu_invoke_async() return                                       */
    uint64_t wall_cycles;  /* M55 DWT cycles from just before invoke to just after the poll ends.
                            * wall_cycles - cycles is the software dispatch overhead, the
                            * number the 150 us budget is checked against.                       */
} wh_npu_perf_t;

/* STATUS bits, from the runner. ST_BUS is the explicit "the EXT port did not decode that address"
 * indicator; treat it as a hard failure and never as a slow path. */
#define WH_NPU_ST_BUS     (1u << 2)
#define WH_NPU_ST_CMDPE   (1u << 4)
#define WH_NPU_ST_CMDEND  (1u << 5)
#define WH_NPU_ST_ECC     (1u << 8)
#define WH_NPU_ST_BRANCH  (1u << 9)
#define WH_NPU_ST_FAULTS  (WH_NPU_ST_BUS | WH_NPU_ST_CMDPE | WH_NPU_ST_ECC | WH_NPU_ST_BRANCH)

/* Return codes. */
#define WH_NPU_OK          0
#define WH_NPU_E_INIT    (-1)   /* ethosu_init() refused; perf->rc carries the driver's code   */
#define WH_NPU_E_ARG     (-2)   /* no command stream, or too many regions                      */
#define WH_NPU_E_INVOKE  (-3)   /* ethosu_invoke_async() refused                               */
#define WH_NPU_E_FAULT   (-4)   /* STATUS came back with a fault bit; perf->status says which  */
#define WH_NPU_E_TIMEOUT (-5)   /* the guard bound expired without CMDEND or a fault           */
#define WH_NPU_E_BUSY    (-6)   /* an invocation is already in flight on this device           */
#define WH_NPU_E_ABSENT  (-7)   /* the ID register does not read back as an Ethos-U            */

/* API */

/* Bring one device up: ethosu_init(secure=1, priv=1) at its base, PMU enabled with
 * NPU_ACTIVE/MAC_ACTIVE on counters 0 and 1. Idempotent. Returns WH_NPU_OK or WH_NPU_E_*.
 *
 * Note on coherency. The runner calls SCB_DisableDCache() before touching the NPU, because the
 * U85 reads SRAM directly and does not snoop L1. This library does not disable the D-cache -- the
 * app needs it for the front end and for PSRAM writes. Instead every buffer handed to the NPU is
 * cleaned before the invocation and invalidated after it, by wh_npu_run(). If you use the
 * begin/poll/end triple you own that maintenance yourself; wh_npu_publish() and wh_npu_consume()
 * are provided so you do not have to reimplement it. */
int wh_npu_init(wh_npu_id_t id);
void wh_npu_deinit(wh_npu_id_t id);

/* Read the Ethos-U ID and CONFIG registers without initialising anything. Returns 0 if the read
 * looks like an Ethos-U (nonzero, plausible architecture nibble), WH_NPU_E_ABSENT otherwise.
 * It answers, in one run, whether there really is a second NPU at 0x400E1000. */
int wh_npu_probe(wh_npu_id_t id, uint32_t *id_reg, uint32_t *config_reg);

/* Blocking invocation: publish, dispatch, poll STATUS, read the PMU, consume. `perf` may be NULL.
 *
 * `regions` is indexed exactly as the command stream's region indices are -- region i of the Vela
 * output is regions[i]. Vela chooses those indices itself; recover them from its
 * --verbose-register-command-stream output, as a multi-region stager's recover_layout does, and
 * put them
 * in the wh_graph_desc. Getting this wrong does not fail loudly: an unmapped region resolves
 * against base 0 and the NPU reads whatever is at 0. */
int wh_npu_run(wh_npu_id_t id, const wh_npu_model_t *model,
               const wh_npu_region_t *regions, uint32_t n_regions,
               wh_npu_perf_t *perf);

/* Asynchronous triple, for overlapping an invocation with M55 work (the argmax / gather / trie
 * path, which Vela cannot place) or with a weight-stream DMA. */
int wh_npu_begin(wh_npu_id_t id, const wh_npu_model_t *model,
                 const wh_npu_region_t *regions, uint32_t n_regions);
/* 0 = still running, 1 = finished cleanly, negative = WH_NPU_E_*. Never blocks. */
int wh_npu_poll(wh_npu_id_t id);
/* Block until done, fill `perf`. Safe to call after wh_npu_poll() has already returned 1. */
int wh_npu_end(wh_npu_id_t id, wh_npu_perf_t *perf);

/* Cache maintenance for NPU-visible buffers. Clean before the NPU reads; invalidate after it
 * writes. Separate from wh_cache.h's generic helpers only so the intent is legible at the call
 * site and so the cost lands inside the timed region where it belongs. */
void wh_npu_publish(const void *addr, uint32_t bytes);   /* CPU wrote it, NPU will read it  */
void wh_npu_consume(const void *addr, uint32_t bytes);   /* NPU wrote it, CPU will read it  */

/* PMU control. On by default. Turn it off in a production decode loop: the counters are read and
 * reset per invocation, and at 3-5 invocations per token that is pure overhead once the numbers
 * have been taken. With the PMU off, wh_npu_perf_t's cycles/npu_active/mac_active are 0 and
 * wall_cycles is still valid. */
void wh_npu_pmu_enable(wh_npu_id_t id, int on);

/* Running totals across every invocation on a device, so a phase can be summarised without the
 * caller accumulating. Reset at wh_npu_init(). */
uint64_t wh_npu_total_cycles(wh_npu_id_t id);
uint64_t wh_npu_total_macs(wh_npu_id_t id);
uint64_t wh_npu_total_wall(wh_npu_id_t id);
uint32_t wh_npu_invocations(wh_npu_id_t id);
uint32_t wh_npu_faults(wh_npu_id_t id);

#endif /* WH_NPU_H */
