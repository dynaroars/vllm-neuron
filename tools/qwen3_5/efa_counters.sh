#!/bin/bash
# Snapshot EFA hardware counters on a host. Called before/after a transfer
# attempt so we can see whether packets actually leave one box and arrive at
# the other. This is the one probe that cannot be confused by a broken test
# harness: it is the adapter's own view.
C=/sys/class/infiniband/rdmap50s0/ports/1/hw_counters
for k in tx_pkts tx_bytes rx_pkts rx_bytes send_wrs recv_wrs rx_drops \
         retrans_pkts retrans_timeout_events unresponsive_remote_events \
         impaired_remote_conn_events; do
  printf '%s=%s ' "$k" "$(cat $C/$k 2>/dev/null)"
done
echo
