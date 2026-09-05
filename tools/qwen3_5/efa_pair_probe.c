/* Minimal two-host libfabric EFA message exchange.
 *
 * The decisive test. No MPI, no Neuron, no libnccom -- just libfabric on the
 * SRD "efa" fabric. Raw EFA addresses are exchanged over an ordinary TCP
 * socket (which we already know works between these hosts), inserted into the
 * address vector, and then each side sends one message to the other.
 *
 *   PASS -> EFA moves data between these instances; the network, the security
 *           group and the subnet are all fine, and cross-node Neuron
 *           collectives fail for a reason above the fabric.
 *   FAIL -> EFA itself does not carry traffic between these instances, and the
 *           problem is network/infrastructure, not the Neuron stack.
 *
 * Usage:  fi_pair              (server, waits on TCP 47600)
 *         fi_pair <server_ip>  (client)
 */
#include <rdma/fabric.h>
#include <rdma/fi_domain.h>
#include <rdma/fi_endpoint.h>
#include <rdma/fi_cm.h>
#include <rdma/fi_errno.h>
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define PORT 47600
#define ADDRLEN 32

#define CHECK(rc, what)                                                        \
    do {                                                                       \
        if ((rc)) {                                                            \
            fprintf(stderr, "FAIL %s: %d (%s)\n", (what), (int)(rc),           \
                    fi_strerror((int)-(rc)));                                  \
            return 2;                                                          \
        }                                                                      \
    } while (0)

static struct fid_cq *g_cq;

/* EAGAIN is flow control, not failure: retry while driving progress. */
static int post_retry(int (*fn)(void *), void *arg) {
    struct fi_cq_entry tmp;
    int rc, tries = 0;
    do {
        rc = fn(arg);
        if (rc == -FI_EAGAIN) { fi_cq_read(g_cq, &tmp, 1); tries++; }
    } while (rc == -FI_EAGAIN && tries < 1000000);
    return rc;
}

struct sctx { struct fid_ep *ep; void *buf; size_t len; void *desc; fi_addr_t dst; };
static int do_send(void *a) {
    struct sctx *s = a;
    return fi_send(s->ep, s->buf, s->len, s->desc, s->dst, NULL);
}
static int do_recv(void *a) {
    struct sctx *s = a;
    return fi_recv(s->ep, s->buf, s->len, s->desc, FI_ADDR_UNSPEC, NULL);
}

/* Swap ADDRLEN raw bytes with the peer over TCP. */
static int exchange(const char *server_ip, char *mine, char *theirs) {
    int fd, rc;
    struct sockaddr_in sa;
    memset(&sa, 0, sizeof sa);
    sa.sin_family = AF_INET;
    sa.sin_port = htons(PORT);

    if (!server_ip) {
        int ls = socket(AF_INET, SOCK_STREAM, 0);
        int on = 1;
        setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &on, sizeof on);
        sa.sin_addr.s_addr = INADDR_ANY;
        if (bind(ls, (struct sockaddr *)&sa, sizeof sa)) { perror("bind"); return -1; }
        if (listen(ls, 1)) { perror("listen"); return -1; }
        fprintf(stderr, "[server] waiting for peer on tcp/%d\n", PORT);
        fd = accept(ls, NULL, NULL);
        if (fd < 0) { perror("accept"); return -1; }
        close(ls);
    } else {
        fd = socket(AF_INET, SOCK_STREAM, 0);
        inet_pton(AF_INET, server_ip, &sa.sin_addr);
        for (int i = 0; i < 60; i++) {
            if (connect(fd, (struct sockaddr *)&sa, sizeof sa) == 0) break;
            if (i == 59) { perror("connect"); return -1; }
            struct timespec ts = {0, 200000000}; nanosleep(&ts, NULL);
        }
    }
    rc = write(fd, mine, ADDRLEN);
    if (rc != ADDRLEN) { perror("write"); return -1; }
    size_t got = 0;
    while (got < ADDRLEN) {
        rc = read(fd, theirs + got, ADDRLEN - got);
        if (rc <= 0) { perror("read"); return -1; }
        got += rc;
    }
    close(fd);
    return 0;
}

int main(int argc, char **argv) {
    const char *server_ip = (argc > 1) ? argv[1] : NULL;
    const char *role = server_ip ? "client" : "server";

    struct fi_info *hints = fi_allocinfo(), *info = NULL;
    hints->ep_attr->type = FI_EP_RDM;
    hints->caps = FI_MSG;
    hints->mode = FI_CONTEXT | FI_CONTEXT2;
    hints->domain_attr->mr_mode =
        FI_MR_LOCAL | FI_MR_ALLOCATED | FI_MR_PROV_KEY | FI_MR_VIRT_ADDR;
    hints->fabric_attr->prov_name = strdup("efa");
    hints->fabric_attr->name = strdup("efa"); /* SRD, not efa-direct */

    CHECK(fi_getinfo(FI_VERSION(1, 18), NULL, NULL, 0, hints, &info), "fi_getinfo");
    printf("[%s] provider=%s fabric=%s domain=%s\n", role,
           info->fabric_attr->prov_name, info->fabric_attr->name,
           info->domain_attr->name);

    struct fid_fabric *fab; struct fid_domain *dom; struct fid_ep *ep;
    struct fid_av *av; struct fid_cq *cq;
    CHECK(fi_fabric(info->fabric_attr, &fab, NULL), "fi_fabric");
    CHECK(fi_domain(fab, info, &dom, NULL), "fi_domain");

    struct fi_cq_attr cqa; memset(&cqa, 0, sizeof cqa);
    cqa.format = FI_CQ_FORMAT_CONTEXT; cqa.size = 64;
    CHECK(fi_cq_open(dom, &cqa, &cq, NULL), "fi_cq_open");
    g_cq = cq;

    struct fi_av_attr ava; memset(&ava, 0, sizeof ava);
    ava.type = FI_AV_TABLE;
    CHECK(fi_av_open(dom, &ava, &av, NULL), "fi_av_open");

    CHECK(fi_endpoint(dom, info, &ep, NULL), "fi_endpoint");
    CHECK(fi_ep_bind(ep, &av->fid, 0), "bind av");
    CHECK(fi_ep_bind(ep, &cq->fid, FI_TRANSMIT | FI_RECV), "bind cq");
    CHECK(fi_enable(ep), "fi_enable");

    char mine[ADDRLEN], theirs[ADDRLEN];
    size_t alen = ADDRLEN;
    CHECK(fi_getname(&ep->fid, mine, &alen), "fi_getname");
    printf("[%s] local endpoint ready (addrlen=%zu)\n", role, alen);

    if (exchange(server_ip, mine, theirs)) {
        printf("EFA_PAIR RESULT=TCP_EXCHANGE_FAILED\n");
        return 2;
    }
    printf("[%s] exchanged raw EFA addresses over TCP\n", role);

    fi_addr_t peer;
    int n = fi_av_insert(av, theirs, 1, &peer, 0, NULL);
    if (n != 1) { fprintf(stderr, "FAIL fi_av_insert: %d\n", n); return 2; }
    printf("[%s] peer address inserted into AV\n", role);

    char *sbuf = calloc(1, 4096), *rbuf = calloc(1, 4096);
    snprintf(sbuf, 64, "HELLO-FROM-%s", role);
    struct fid_mr *smr = NULL, *rmr = NULL;
    CHECK(fi_mr_reg(dom, sbuf, 4096, FI_SEND, 0, 0, 0, &smr, NULL), "mr_reg send");
    CHECK(fi_mr_reg(dom, rbuf, 4096, FI_RECV, 0, 0, 0, &rmr, NULL), "mr_reg recv");

    struct sctx r = {ep, rbuf, 4096, fi_mr_desc(rmr), 0};
    struct sctx s = {ep, sbuf, 64, fi_mr_desc(smr), peer};
    CHECK(post_retry(do_recv, &r), "fi_recv");
    CHECK(post_retry(do_send, &s), "fi_send");
    printf("[%s] posted recv + send over EFA, polling 20s...\n", role);

    struct fi_cq_entry ce; int got = 0;
    struct timespec t0, now; clock_gettime(CLOCK_MONOTONIC, &t0);
    while (got < 2) {
        int rc = fi_cq_read(cq, &ce, 1);
        if (rc == 1) { got++; continue; }
        if (rc == -FI_EAGAIN) {
            clock_gettime(CLOCK_MONOTONIC, &now);
            if (now.tv_sec - t0.tv_sec > 20) {
                printf("[%s] TIMEOUT with %d/2 completions\n", role, got);
                printf("EFA_PAIR RESULT=TIMEOUT\n");
                return 1;
            }
            continue;
        }
        if (rc == -FI_EAVAIL) {
            struct fi_cq_err_entry err; memset(&err, 0, sizeof err);
            fi_cq_readerr(cq, &err, 0);
            fprintf(stderr, "[%s] CQ ERROR err=%d prov_errno=%d %s\n", role,
                    err.err, err.prov_errno,
                    fi_cq_strerror(cq, err.prov_errno, err.err_data, NULL, 0));
            printf("EFA_PAIR RESULT=CQERR\n");
            return 1;
        }
        CHECK(rc, "fi_cq_read");
    }

    printf("[%s] completions=%d received='%s'\n", role, got, rbuf);
    printf("EFA_PAIR RESULT=%s\n", rbuf[0] ? "PASS" : "EMPTY");
    return 0;
}

/* Build and run:
 *
 *   gcc -O2 -o efa_pair_probe efa_pair_probe.c \
 *       -I/opt/amazon/efa/include -L/opt/amazon/efa/lib -lfabric
 *
 *   # loopback on one host (expected: PASS)
 *   LD_LIBRARY_PATH=/opt/amazon/efa/lib ./efa_pair_probe
 *
 *   # across two hosts: server first, then client
 *   LD_LIBRARY_PATH=/opt/amazon/efa/lib ./efa_pair_probe             # host A
 *   LD_LIBRARY_PATH=/opt/amazon/efa/lib ./efa_pair_probe <A_ip>      # host B
 *
 * Watch the adapter counters either side with efa_counters.sh: send_wrs
 * rising while tx_pkts stays flat means nothing reached the wire.
 * See docs/model-dev/qwen3-5-tp8-multinode.md.
 */
