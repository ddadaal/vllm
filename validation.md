# CSA-linear MLA host staging: validation evidence

Addresses are replaced with environment variables or labels. These are synthetic prompts and aggregate exports only. No production requests, model weights, or page digests are included.

## CPU regression: same tests on both trees

Base 185ea34ad6fd8828f78063b9422ff9c90f7c1de5; candidate 3ba9485e675ebc2f5b04d77bf68333f726df7d07 (tree 9cc0fb60fcdee0af458ab668f26b05167beb394d). The signed PR commit `4ec9e071df715003f3a404f3b9504e74c5bfdc85` has the identical Git tree. Use it as CANDIDATE. Apply only the candidate test file to the base for the negative control. Use the same checkout in PYTHONPATH for tests and vLLM; do not import the installed vLLM package.

The CPU runner used the v0.35.0 image for dependencies only, Python 3.14, offline facebook/opt-125m config, no CUDA device, and the following platform overrides. Install the root test dependencies (including tblib and meteorjson) for the separate Push suite. The harness used a symlink to the source tests directory. Replace the revision variables with locally available commits after review.

```bash
export HF_HUB_OFFLINE=1 PYTHONPATH="$PWD"
git restore --source="$CANDIDATE" -- tests/v1/kv_connector/unit/test_nixl_desc_geometry.py  # disposable baseline checkout only
python3 -c "import pytest,sys; from vllm.platforms import current_platform; current_platform.device_type=\"cpu\"; current_platform.support_hybrid_kv_cache=lambda: True; current_platform.discover_numa_topology=lambda: [[0,1]]; current_platform.is_pin_memory_available=lambda: False; import vllm.utils.torch_utils as tu; tu.PIN_MEMORY=False; sys.exit(pytest.main(sys.argv[1:]))" --confcutdir=tests/v1/kv_connector/unit --disable-warnings -q tests/v1/kv_connector/unit/test_nixl_desc_geometry.py -k "csa_host or csa_device" --tb=short
# Repeat in the complete candidate checkout, not the test-only baseline:
python3 -c "import pytest,sys; from vllm.platforms import current_platform; current_platform.device_type=\"cpu\"; current_platform.support_hybrid_kv_cache=lambda: True; current_platform.discover_numa_topology=lambda: [[0,1]]; current_platform.is_pin_memory_available=lambda: False; import vllm.utils.torch_utils as tu; tu.PIN_MEMORY=False; sys.exit(pytest.main(sys.argv[1:]))" --confcutdir=tests/v1/kv_connector/unit --disable-warnings -q tests/v1/kv_connector/unit/test_nixl_desc_geometry.py -k "csa_host or csa_device" --tb=short
python3 -c "import pytest,sys; from vllm.platforms import current_platform; current_platform.device_type=\"cpu\"; current_platform.support_hybrid_kv_cache=lambda: True; current_platform.discover_numa_topology=lambda: [[0,1]]; current_platform.is_pin_memory_available=lambda: False; import vllm.utils.torch_utils as tu; tu.PIN_MEMORY=False; sys.exit(pytest.main(sys.argv[1:]))" --confcutdir=tests/v1/kv_connector/unit --disable-warnings -q tests/v1/kv_connector/unit/test_nixl_desc_geometry.py tests/v1/kv_connector/unit/test_nixl_connector_hma.py -m cpu_test --tb=short
python3 -c "import pytest,sys; from vllm.platforms import current_platform; current_platform.device_type=\"cpu\"; current_platform.dist_backend=\"gloo\"; current_platform.support_hybrid_kv_cache=lambda: True; current_platform.discover_numa_topology=lambda: [[0,1]]; current_platform.is_pin_memory_available=lambda: False; import vllm.utils.torch_utils as tu; tu.PIN_MEMORY=False; sys.exit(pytest.main(sys.argv[1:]))" --confcutdir=tests --disable-warnings -q tests/v1/kv_connector/unit/test_nixl_push_connector.py --tb=short
```

### Pre-fix boundary case

The extra guard was exercised with an untruncated prompt and two requested output tokens on the producer. Before the guard, the scheduler retained a limit of two in all four cases. This pre-fix run included test changes not yet committed.

```text
=================================== FAILURES ===================================
__________ test_csa_host_final_chunk_includes_existing_ring[12-False] __________
tests/v1/kv_connector/unit/test_nixl_desc_geometry.py:2391: in test_csa_host_final_chunk_includes_existing_ring
    assert req.max_tokens == 1
E   assert 2 == 1
E    +  where 2 = <vllm.v1.request.Request object at 0x7fc7866e6ba0>.max_tokens

4 failed, 337 deselected, 46 warnings in 17.33s
```

### Base: raw negative control

```text
FFFFFF...FFFF                                                            [100%]
=================================== FAILURES ===================================
__________ test_csa_host_final_chunk_includes_existing_ring[12-False] __________
tests/v1/kv_connector/unit/test_nixl_desc_geometry.py:2391: in test_csa_host_final_chunk_includes_existing_ring
    assert req.max_tokens == 1
E   assert 2 == 1
E    +  where 2 = <vllm.v1.request.Request object at 0x7fd69bff2900>.max_tokens
------------------------------ Captured log call -------------------------------
WARNING  vllm.platforms.interface:interface.py:1518 Current platform cpu does not have 'device_name' attribute.
__________ test_csa_host_final_chunk_includes_existing_ring[12-True] ___________
tests/v1/kv_connector/unit/test_nixl_desc_geometry.py:2391: in test_csa_host_final_chunk_includes_existing_ring
    assert req.max_tokens == 1
E   assert 2 == 1
E    +  where 2 = <vllm.v1.request.Request object at 0x7fd69bff3230>.max_tokens
__________ test_csa_host_final_chunk_includes_existing_ring[16-False] __________
tests/v1/kv_connector/unit/test_nixl_desc_geometry.py:2391: in test_csa_host_final_chunk_includes_existing_ring
    assert req.max_tokens == 1
E   assert 2 == 1
E    +  where 2 = <vllm.v1.request.Request object at 0x7fd69bff3620>.max_tokens
__________ test_csa_host_final_chunk_includes_existing_ring[16-True] ___________
tests/v1/kv_connector/unit/test_nixl_desc_geometry.py:2391: in test_csa_host_final_chunk_includes_existing_ring
    assert req.max_tokens == 1
E   assert 2 == 1
E    +  where 2 = <vllm.v1.request.Request object at 0x7fd69bff38c0>.max_tokens
______________________ test_csa_host_rejects_mamba_state _______________________
tests/v1/kv_connector/unit/test_nixl_desc_geometry.py:2431: in test_csa_host_rejects_mamba_state
    with pytest.raises(NotImplementedError, match="without Mamba state"):
         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
E   AssertionError: Regex pattern did not match.
E     Expected regex: 'without Mamba state'
E     Actual message: 'NIXL host staging does not preserve CSA-linear shared tensors.'
____________________ test_csa_host_rejects_head_split_pages ____________________
tests/v1/kv_connector/unit/test_nixl_desc_geometry.py:2437: in test_csa_host_rejects_head_split_pages
    with pytest.raises(NotImplementedError, match="requires contiguous pages"):
         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
E   AssertionError: Regex pattern did not match.
E     Expected regex: 'requires contiguous pages'
E     Actual message: 'NIXL host staging does not preserve CSA-linear shared tensors.'
_ test_csa_host_stages_only_the_page_owned_by_each_group[False-NixlPullConnectorWorker] _
tests/v1/kv_connector/unit/test_nixl_desc_geometry.py:2482: in test_csa_host_stages_only_the_page_owned_by_each_group
    worker = _make_shared_base_ring_worker(
tests/v1/kv_connector/unit/test_nixl_desc_geometry.py:2343: in _make_shared_base_ring_worker
    worker.register_kv_caches(
/src/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py:1549: in register_kv_caches
    raise NotImplementedError(
E   NotImplementedError: NIXL host staging does not preserve CSA-linear shared tensors.
_ test_csa_host_stages_only_the_page_owned_by_each_group[False-NixlPushConnectorWorker] _
tests/v1/kv_connector/unit/test_nixl_desc_geometry.py:2482: in test_csa_host_stages_only_the_page_owned_by_each_group
    worker = _make_shared_base_ring_worker(
tests/v1/kv_connector/unit/test_nixl_desc_geometry.py:2343: in _make_shared_base_ring_worker
    worker.register_kv_caches(
/src/vllm/distributed/kv_transfer/kv_connector/v1/nixl/push_worker.py:162: in register_kv_caches
    super().register_kv_caches(kv_caches)
/src/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py:1549: in register_kv_caches
    raise NotImplementedError(
E   NotImplementedError: NIXL host staging does not preserve CSA-linear shared tensors.
_ test_csa_host_stages_only_the_page_owned_by_each_group[True-NixlPullConnectorWorker] _
tests/v1/kv_connector/unit/test_nixl_desc_geometry.py:2482: in test_csa_host_stages_only_the_page_owned_by_each_group
    worker = _make_shared_base_ring_worker(
tests/v1/kv_connector/unit/test_nixl_desc_geometry.py:2343: in _make_shared_base_ring_worker
    worker.register_kv_caches(
/src/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py:1549: in register_kv_caches
    raise NotImplementedError(
E   NotImplementedError: NIXL host staging does not preserve CSA-linear shared tensors.
_ test_csa_host_stages_only_the_page_owned_by_each_group[True-NixlPushConnectorWorker] _
tests/v1/kv_connector/unit/test_nixl_desc_geometry.py:2482: in test_csa_host_stages_only_the_page_owned_by_each_group
    worker = _make_shared_base_ring_worker(
tests/v1/kv_connector/unit/test_nixl_desc_geometry.py:2343: in _make_shared_base_ring_worker
    worker.register_kv_caches(
/src/vllm/distributed/kv_transfer/kv_connector/v1/nixl/push_worker.py:162: in register_kv_caches
    super().register_kv_caches(kv_caches)
/src/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py:1549: in register_kv_caches
    raise NotImplementedError(
E   NotImplementedError: NIXL host staging does not preserve CSA-linear shared tensors.
=========================== short test summary info ============================
FAILED tests/v1/kv_connector/unit/test_nixl_desc_geometry.py::test_csa_host_final_chunk_includes_existing_ring[12-False]
FAILED tests/v1/kv_connector/unit/test_nixl_desc_geometry.py::test_csa_host_final_chunk_includes_existing_ring[12-True]
FAILED tests/v1/kv_connector/unit/test_nixl_desc_geometry.py::test_csa_host_final_chunk_includes_existing_ring[16-False]
FAILED tests/v1/kv_connector/unit/test_nixl_desc_geometry.py::test_csa_host_final_chunk_includes_existing_ring[16-True]
FAILED tests/v1/kv_connector/unit/test_nixl_desc_geometry.py::test_csa_host_rejects_mamba_state
FAILED tests/v1/kv_connector/unit/test_nixl_desc_geometry.py::test_csa_host_rejects_head_split_pages
FAILED tests/v1/kv_connector/unit/test_nixl_desc_geometry.py::test_csa_host_stages_only_the_page_owned_by_each_group[False-NixlPullConnectorWorker]
FAILED tests/v1/kv_connector/unit/test_nixl_desc_geometry.py::test_csa_host_stages_only_the_page_owned_by_each_group[False-NixlPushConnectorWorker]
FAILED tests/v1/kv_connector/unit/test_nixl_desc_geometry.py::test_csa_host_stages_only_the_page_owned_by_each_group[True-NixlPullConnectorWorker]
FAILED tests/v1/kv_connector/unit/test_nixl_desc_geometry.py::test_csa_host_stages_only_the_page_owned_by_each_group[True-NixlPushConnectorWorker]
10 failed, 3 passed, 328 deselected, 46 warnings in 19.22s
```

### Candidate: focused, CPU geometry/HMA, Push (three separate runs)

```text
.............                                                            [100%]
13 passed, 328 deselected, 46 warnings in 16.42s
[stderr]
/src/vllm/__init__.py:7: RuntimeWarning: Failed to read commit hash:
No module named 'vllm._version'
  from .version import __version__, __version_tuple__  # isort:skip

423 passed, 6 deselected, 77 warnings in 552.24s (0:09:12)
89 passed in 136.94s (0:02:16)
```

The geometry/HMA run includes the focused tests. Six tests outside the CPU marker are not counted. The Push suite exercises simulated transports, not a network WRITE. The missing `_version` warning is from an archived Python source tree.

## Physical deployment: previous runtime revision

Hardware measurements use 4e74be1a11f929a9b4714b25a82ad11aeb8939fb, compared to 0de17f47d85b047f4180db3d5ef06b12ae884fb5, not the later local squash. The later change caps a CSA prefill request at one output token even without prompt backoff; these trials already requested one. Other differences include a non-CSA early return, tests, documentation and newer upstream code.

Two hosts, each 8 NVIDIA RTX PRO 5000 Blackwell 72 GB, dual 200 Gbit/s IB, separate client machine. Python 3.14.11, torch 2.14.0+cu132, NIXL 1.6.0. vLLM image 0.36.0rc1.dev409+g9192bb291, amd64 manifest `sha256:257b3d129ea722fe2560f0c1a796d1141f094ffd407d62c4dc3b30fd27406f90`. From that image to the baseline, all vllm/ runtime changes were Python. These are the equivalent source overlays in a disposable container (mount read-only in the actual deployment):

```bash
# SRC is a checkout of the tested baseline or GPU-tested PR revision.
SITE=$(python3 -c 'import pathlib,vllm;print(pathlib.Path(vllm.__file__).parents[1])')
for f in vllm/model_executor/models/cohere_compass.py vllm/model_executor/models/qwen3_vl.py vllm/model_executor/models/utils.py; do cp "$SRC/$f" "$SITE/$f"; done
if [[ ${PATCHED:-0} == 1 ]]; then
  for f in vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_scheduler.py; do cp "$SRC/$f" "$SITE/$f"; done
fi
```

Use a fresh process per configuration, a 64 GiB shared-memory volume and local compilation caches. Set `WEIGHTS` to the local checkpoint directory with its matching template. Set `ROLE=single` on both for paired direct baselines, then `producer` and `consumer` on the two patched hosts for PD. `CHECKSUM=true` for validation only, `false` for performance. Adapt NIC names and IPs.

```bash
# In each matching runtime, set WEIGHTS, BIND_IP, IB_IP, ROLE, CHECKSUM.
set -eu
export MODEL=DeepSeek-V4.1-Flash-1214
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_V1=1 OMP_NUM_THREADS=4
export NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME=eth0 UCX_LOG_LEVEL=warn
export VLLM_HOST_IP="$BIND_IP" VLLM_NIXL_SIDE_CHANNEL_HOST="$IB_IP" VLLM_NIXL_SIDE_CHANNEL_PORT=15600
export UCX_TLS=rc,sm,self,cuda_copy UCX_NET_DEVICES=mlx5_4:1,mlx5_5:1
export UCX_IB_GPU_DIRECT_RDMA=no UCX_MAX_RMA_RAILS=2 UCX_MAX_RNDV_RAILS=2
extra=()
case "$ROLE" in
  producer|consumer)
    cfg=$(printf '{"kv_connector":"NixlConnector","kv_role":"kv_%s","kv_buffer_device":"cpu","enable_kv_checksum":%s,"kv_load_failure_policy":"fail"}' "$ROLE" "$CHECKSUM")
    extra=(--kv-transfer-config "$cfg");;
  single) ;;
  *) exit 2;;
esac
vllm serve "$WEIGHTS" --host "$BIND_IP" --port 18080 --served-model-name "$MODEL" \
  --chat-template "$WEIGHTS/chat_template.jinja" --max-model-len 1048576 \
  --enable-prefix-caching --speculative-config '{"method":"dspark","num_speculative_tokens":5}' \
  --tensor-parallel-size 8 --enable-expert-parallel --distributed-executor-backend mp \
  --load-format safetensors --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":8}' \
  --gpu-memory-utilization 0.98 --max-num-seqs 64 --kv-cache-dtype fp8 \
  --kv-cache-memory-bytes 12884901888 "${extra[@]}"
```

## Native checksum and retrieval probe

Set P_HOST/D_HOST to the HTTP addresses, without scheme or port. Run this Python snippet with arguments `1 55 816 3200 6550 26200 104850`. The isolated local reference uses a new cache salt. This tests retrieval and transfer, not model quality equivalence. DELTA is the absolute difference of first generated token log probabilities, not a distance between distributions.

```python
import os,time,requests,uuid,sys,json
p,d=["http://%s:18080"%i for i in [os.environ["P_HOST"],os.environ["D_HOST"]]]
def req(endpoint,body):
 t=time.monotonic(); r=requests.post(endpoint+"/v1/completions",json=body,timeout=1800)
 if not r.ok:print(r.status_code,r.text[:1000]);r.raise_for_status()
 x=r.json();print(endpoint,round(time.monotonic()-t,3),x["usage"],repr(x["choices"][0]["text"][:130]),flush=True);return x
def metrics():
 return {a.split("{")[0]:float(a.split()[-1]) for a in requests.get(d+"/metrics",timeout=10).text.splitlines() if a.startswith("vllm:") and ("nixl" in a or "kv_transfer" in a or "prompt_tokens_by_source" in a and "external" in a) and "_bucket" not in a and "_created" not in a}
for size in map(int,sys.argv[1:]):
 key="abcde-123456"
 prompt=key+"\nRemember this exact numeric code: "+str(700000+size)+".\n"+"This line is only padding. Ignore it.\n"*size+"\nPlease repeat the numeric code above, then list the numbers from 1 through 15.\nAnswer:"
 body=dict(prompt=prompt,temperature=0,max_tokens=8,logprobs=5,cache_salt=str(uuid.uuid4()),model="DeepSeek-V4.1-Flash-1214",return_token_ids=True)
 before=metrics()
 pre=req(p,dict(body,max_tokens=1,kv_transfer_params=dict(do_remote_decode=True,do_remote_prefill=False)))
 params=pre["kv_transfer_params"];assert params.get("kv_checksums"),list(params);print("checksums",len(params["kv_checksums"]));print({k:params[k] for k in ("remote_host","remote_port","remote_num_tokens")},list(map(len,params["remote_block_ids"])),flush=True)
 dec=req(d,dict(body,kv_transfer_params=params))
 after=metrics();print("metrics delta",{k:v-before.get(k,0) for k,v in after.items() if v!=before.get(k,0)},flush=True)
 ref=req(d,dict(body,cache_salt=str(uuid.uuid4())))
 a,b=[x["choices"][0] for x in (dec,ref)]
 for i,(u,v) in enumerate(zip(a["token_ids"],b["token_ids"])):
  if u!=v:
   print("first diff",i,a["logprobs"]["top_logprobs"][i],b["logprobs"]["top_logprobs"][i]);break
 print("DELTA",abs(a["logprobs"]["token_logprobs"][0]-b["logprobs"]["token_logprobs"][0]))
 print("code",str(700000+size) in a["text"],str(700000+size) in b["text"]);print("MATCH",a["text"]==b["text"],a.get("token_ids")==b.get("token_ids"),flush=True)
```

### Raw probe output (IP labels substituted)

```text
http://P_HOST:18080 0.24 {'prompt_tokens': 46, 'total_tokens': 47, 'completion_tokens': 1, 'completion_tokens_details': None} ':'
checksums 368
{'remote_host': 'P_IB', 'remote_port': 15600, 'remote_num_tokens': 45} [2, 2, 2, 2, 2, 2, 2, 2, 1, 1]
http://D_HOST:18080 0.402 {'prompt_tokens': 46, 'total_tokens': 54, 'completion_tokens': 8, 'completion_tokens_details': None} ' 700001. 1, '
metrics delta {'vllm:nixl_xfer_time_seconds_count': 8.0, 'vllm:nixl_xfer_time_seconds_sum': 0.006392000000000001, 'vllm:nixl_post_time_seconds_count': 8.0, 'vllm:nixl_post_time_seconds_sum': 0.001385, 'vllm:nixl_bytes_transferred_count': 8.0, 'vllm:nixl_bytes_transferred_sum': 14799360.0, 'vllm:nixl_num_descriptors_count': 8.0, 'vllm:nixl_num_descriptors_sum': 144.0, 'vllm:prompt_tokens_by_source_total': 45.0}
http://D_HOST:18080 0.081 {'prompt_tokens': 46, 'total_tokens': 54, 'completion_tokens': 8, 'completion_tokens_details': None} ' 700001\n1\n2\n'
first diff 3 {'.': -1.2490661144256592, '\n': -1.2490661144256592, ',': -1.8740661144256592, '.\n': -2.249066114425659, ';': -2.249066114425659} {'\n': -1.0551525354385376, '.': -1.4301525354385376, ',': -1.9301525354385376, '.\n': -2.180152416229248, ';': -2.305152416229248}
DELTA 0.1184532642364502
code True True
MATCH False False
http://P_HOST:18080 0.14 {'prompt_tokens': 586, 'total_tokens': 587, 'completion_tokens': 1, 'completion_tokens_details': None} ':'
checksums 628
{'remote_host': 'P_IB', 'remote_port': 15600, 'remote_num_tokens': 585} [5, 5, 5, 5, 5, 5, 5, 5, 10, 1]
http://D_HOST:18080 0.077 {'prompt_tokens': 586, 'total_tokens': 594, 'completion_tokens': 8, 'completion_tokens_details': None} ' The numeric code is 700055.'
metrics delta {'vllm:nixl_xfer_time_seconds_count': 8.0, 'vllm:nixl_xfer_time_seconds_sum': 0.016418, 'vllm:nixl_post_time_seconds_count': 8.0, 'vllm:nixl_post_time_seconds_sum': 0.0002040000000000002, 'vllm:nixl_bytes_transferred_count': 8.0, 'vllm:nixl_bytes_transferred_sum': 42834432.0, 'vllm:nixl_num_descriptors_count': 8.0, 'vllm:nixl_num_descriptors_sum': 336.0, 'vllm:prompt_tokens_by_source_total': 585.0}
http://D_HOST:18080 0.166 {'prompt_tokens': 586, 'total_tokens': 594, 'completion_tokens': 8, 'completion_tokens_details': None} ' 700055\n1\n2\n'
first diff 0 {' The': -0.8806756734848022, ' ': -1.0056756734848022, ' the': -3.255675792694092, ' Remember': -3.380675792694092, '<｜end▁of▁sentence｜>': -3.505675792694092} {' ': -0.9088239073753357, ' The': -0.9088239073753357, '<｜end▁of▁sentence｜>': -3.2838239669799805, ' the': -3.7838239669799805, ' Remember': -3.9088239669799805}
DELTA 0.028148233890533447
code True True
MATCH False False
http://P_HOST:18080 0.531 {'prompt_tokens': 8196, 'total_tokens': 8197, 'completion_tokens': 1, 'completion_tokens_details': None} ':'
checksums 640
{'remote_host': 'P_IB', 'remote_port': 15600, 'remote_num_tokens': 8195} [5, 5, 5, 5, 5, 5, 5, 5, 129, 1]
http://D_HOST:18080 0.118 {'prompt_tokens': 8196, 'total_tokens': 8204, 'completion_tokens': 8, 'completion_tokens_details': None} ' The numeric code is 700816.'
metrics delta {'vllm:nixl_xfer_time_seconds_count': 8.0, 'vllm:nixl_xfer_time_seconds_sum': 0.03284300000000001, 'vllm:nixl_post_time_seconds_count': 8.0, 'vllm:nixl_post_time_seconds_sum': 0.00023800000000000015, 'vllm:nixl_bytes_transferred_count': 8.0, 'vllm:nixl_bytes_transferred_sum': 154149888.0, 'vllm:nixl_num_descriptors_count': 8.0, 'vllm:nixl_num_descriptors_sum': 408.0, 'vllm:prompt_tokens_by_source_total': 8195.0}
http://D_HOST:18080 0.568 {'prompt_tokens': 8196, 'total_tokens': 8204, 'completion_tokens': 8, 'completion_tokens_details': None} ' 700816. 1, '
first diff 0 {' The': -1.014586329460144, ' ': -1.139586329460144, ' numeric': -2.5145864486694336, ' Code': -3.2645864486694336, '<｜end▁of▁sentence｜>': -3.3895864486694336} {' ': -0.8434247970581055, ' The': -1.2184247970581055, ' Remember': -3.0934247970581055, ' numeric': -3.2184247970581055, '<｜end▁of▁sentence｜>': -3.3434247970581055}
DELTA 0.17116153240203857
code True True
MATCH False False
http://P_HOST:18080 1.963 {'prompt_tokens': 32036, 'total_tokens': 32037, 'completion_tokens': 1, 'completion_tokens_details': None} ':'
checksums 648
{'remote_host': 'P_IB', 'remote_port': 15600, 'remote_num_tokens': 32035} [5, 5, 5, 5, 5, 5, 5, 5, 501, 1]
http://D_HOST:18080 0.184 {'prompt_tokens': 32036, 'total_tokens': 32044, 'completion_tokens': 8, 'completion_tokens_details': None} ' 703200. 1, '
metrics delta {'vllm:nixl_xfer_time_seconds_count': 8.0, 'vllm:nixl_xfer_time_seconds_sum': 0.08276800000000001, 'vllm:nixl_post_time_seconds_count': 8.0, 'vllm:nixl_post_time_seconds_sum': 0.000273, 'vllm:nixl_bytes_transferred_count': 8.0, 'vllm:nixl_bytes_transferred_sum': 502127616.0, 'vllm:nixl_num_descriptors_count': 8.0, 'vllm:nixl_num_descriptors_sum': 384.0, 'vllm:prompt_tokens_by_source_total': 32035.0}
http://D_HOST:18080 1.97 {'prompt_tokens': 32036, 'total_tokens': 32044, 'completion_tokens': 8, 'completion_tokens_details': None} ' 703200. 1, '
DELTA 0.04622763395309448
code True True
MATCH True True
http://P_HOST:18080 4.027 {'prompt_tokens': 65536, 'total_tokens': 65537, 'completion_tokens': 1, 'completion_tokens_details': None} ':'
checksums 648
{'remote_host': 'P_IB', 'remote_port': 15600, 'remote_num_tokens': 65535} [5, 5, 5, 5, 5, 5, 5, 5, 1024, 1]
http://D_HOST:18080 0.294 {'prompt_tokens': 65536, 'total_tokens': 65544, 'completion_tokens': 8, 'completion_tokens_details': None} ' 706550. 1, '
metrics delta {'vllm:nixl_xfer_time_seconds_count': 8.0, 'vllm:nixl_xfer_time_seconds_sum': 0.16072200000000003, 'vllm:nixl_post_time_seconds_count': 8.0, 'vllm:nixl_post_time_seconds_sum': 0.0002919999999999997, 'vllm:nixl_bytes_transferred_count': 8.0, 'vllm:nixl_bytes_transferred_sum': 984815616.0, 'vllm:nixl_num_descriptors_count': 8.0, 'vllm:nixl_num_descriptors_sum': 456.0, 'vllm:prompt_tokens_by_source_total': 65535.0}
http://D_HOST:18080 3.979 {'prompt_tokens': 65536, 'total_tokens': 65544, 'completion_tokens': 8, 'completion_tokens_details': None} ' 706550. 1, '
DELTA 0.054702162742614746
code True True
MATCH True True
http://P_HOST:18080 17.361 {'prompt_tokens': 262036, 'total_tokens': 262037, 'completion_tokens': 1, 'completion_tokens_details': None} ':'
checksums 652
{'remote_host': 'P_IB', 'remote_port': 15600, 'remote_num_tokens': 262035} [5, 5, 5, 5, 5, 5, 5, 5, 4095, 1]
http://D_HOST:18080 0.889 {'prompt_tokens': 262036, 'total_tokens': 262044, 'completion_tokens': 8, 'completion_tokens_details': None} ' 726200. 1, '
metrics delta {'vllm:nixl_xfer_time_seconds_count': 8.0, 'vllm:nixl_xfer_time_seconds_sum': 0.623626, 'vllm:nixl_post_time_seconds_count': 8.0, 'vllm:nixl_post_time_seconds_sum': 0.0005499999999999997, 'vllm:nixl_bytes_transferred_count': 8.0, 'vllm:nixl_bytes_transferred_sum': 3864041472.0, 'vllm:nixl_num_descriptors_count': 8.0, 'vllm:nixl_num_descriptors_sum': 792.0, 'vllm:prompt_tokens_by_source_total': 262035.0}
http://D_HOST:18080 16.995 {'prompt_tokens': 262036, 'total_tokens': 262044, 'completion_tokens': 8, 'completion_tokens_details': None} ' 726200. 1, '
DELTA 0.011066555976867676
code True True
MATCH True True
http://P_HOST:18080 94.714 {'prompt_tokens': 1048536, 'total_tokens': 1048537, 'completion_tokens': 1, 'completion_tokens_details': None} ':'
checksums 652
{'remote_host': 'P_IB', 'remote_port': 15600, 'remote_num_tokens': 1048535} [5, 5, 5, 5, 5, 5, 5, 5, 16384, 1]
http://D_HOST:18080 3.407 {'prompt_tokens': 1048536, 'total_tokens': 1048544, 'completion_tokens': 8, 'completion_tokens_details': None} ' 804850. 1, '
metrics delta {'vllm:nixl_xfer_time_seconds_count': 8.0, 'vllm:nixl_xfer_time_seconds_sum': 2.480799, 'vllm:nixl_post_time_seconds_count': 8.0, 'vllm:nixl_post_time_seconds_sum': 0.00037399999999999977, 'vllm:nixl_bytes_transferred_count': 8.0, 'vllm:nixl_bytes_transferred_sum': 15359467008.0, 'vllm:nixl_num_descriptors_count': 8.0, 'vllm:nixl_num_descriptors_sum': 632.0, 'vllm:prompt_tokens_by_source_total': 1048535.0}
http://D_HOST:18080 92.435 {'prompt_tokens': 1048536, 'total_tokens': 1048544, 'completion_tokens': 8, 'completion_tokens_details': None} ' 804850\n1, 2'
first diff 3 {'.': -1.3619067668914795, '.\n': -1.3619067668914795, '\n': -1.6119067668914795, ',': -1.7369067668914795, ';': -3.1119067668914795} {'\n': -1.3648905754089355, '.\n': -1.4898905754089355, '.': -1.4898905754089355, ',': -1.7398905754089355, ';': -3.1148905754089355}
DELTA 0.12086886167526245
code True True
MATCH False False
```

## Performance reproduction

AIPerf 1.0.14 and AgentX Harness, image digest `sha256:c63855932ee397901ec0889ac2f420b23a254889d9d1c73d1a9b61e46dfe9f60`. One run per point, no statistical confidence interval. The two single instances were measured in parallel on different hosts. For PD only, run the following client-side relay on loopback with aiohttp, P_HOST and D_HOST. This is an isolated benchmark relay, not a public service.

```python
import aiohttp,asyncio,os
from aiohttp import web
P="http://"+os.environ["P_HOST"]+":18080"
D="http://"+os.environ["D_HOST"]+":18080"
async def api(r):
 s=r.app["client"]
 if r.method=="GET":
  async with s.get(D+r.path) as x:return web.Response(body=await x.read(),status=x.status,content_type=x.content_type)
 b=await r.json()
 b["model"]="DeepSeek-V4.1-Flash-1214"
 pre=dict(b,max_tokens=1,stream=False,kv_transfer_params={"do_remote_decode":True,"do_remote_prefill":False})
 for field in ("stream_options","max_completion_tokens","min_tokens"):pre.pop(field,None)
 async with s.post(P+r.path,json=pre) as x:
  if x.status!=200:
   text=await x.text();print("P",x.status,text[:400],flush=True);return web.Response(status=x.status,text=text,content_type="application/json")
  param=(await x.json()).get("kv_transfer_params")
  if not param or not param.get("do_remote_prefill"):raise web.HTTPBadGateway(text="no remote KV metadata")
 b["kv_transfer_params"]=param
 async with s.post(D+r.path,json=b) as x:
  if x.status!=200:
   text=await x.text();print("D",x.status,text[:400],flush=True);return web.Response(status=x.status,text=text,content_type="application/json")
  out=web.StreamResponse(status=200,headers={"Content-Type":x.headers["Content-Type"]})
  await out.prepare(r)
  async for chunk in x.content.iter_any():await out.write(chunk)
  await out.write_eof();return out
async def client(app):
 async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=256),timeout=aiohttp.ClientTimeout(total=3600)) as c:
  app["client"]=c;yield
app=web.Application(client_max_size=64000000)
app.cleanup_ctx.append(client)
for path in ("/v1/chat/completions","/v1/completions"):app.router.add_post(path,api)
for path in ("/health","/v1/models"):app.router.add_get(path,api)
print("proxy",os.getpid(),flush=True)
web.run_app(app,host="127.0.0.1",port=18882,access_log=None)
```

Set URL to the direct base URL for single-node trials, `http://127.0.0.1:18882` for PD, WEIGHTS to the tokenizer directory, MODEL to the served model and OUT to a new per-point directory. Run each command with C=1 then C=32, synthetic first. Single-node tests also ran synthetic C=16 and 64 and began a 64K warmup before the matrix was narrowed. Caches were not cleared between points. No 64K or C=16/64 results enter this comparison.

```bash
aiperf profile --url "$URL" --endpoint /v1/chat/completions --endpoint-type chat --model "$MODEL" --tokenizer "$WEIGHTS" --tokenizer-trust-remote-code --streaming --isl 1024 --osl 512 --isl-stddev 0 --osl-stddev 0 --concurrency "$C" --benchmark-duration 900 --benchmark-grace-period 900 --warmup-duration 60 --use-legacy-max-tokens --use-server-token-count --extra-inputs '{"temperature":0,"ignore_eos":true}' --random-seed 42 --no-server-metrics --no-gpu-telemetry --request-timeout-seconds 3600 --ui none --export-level records --output-artifact-dir "$OUT"
agentx profile --scenario agentx --url "$URL" --endpoint /v1/chat/completions --model "$MODEL" --tokenizer "$WEIGHTS" --tokenizer-trust-remote-code --public-dataset semianalysis_cc_traces_weka_062126_256k --max-context-length 262144 --concurrency "$C" --benchmark-duration 900 --benchmark-grace-period 900 --warmup-requests-per-lane 2 --warmup-grace-period 900 --use-server-token-count --random-seed 42 --no-server-metrics --no-gpu-telemetry --request-timeout-seconds 3600 --ui none --export-level records --output-artifact-dir "$OUT"
```

### Exported aggregate fields (JSONL, one object per point)

Field selection only, retaining unrounded values from profile_export_aiperf.json. The single patched synthetic C=32 run had one ServerDisconnectedError. The data do not support a general speedup claim.

```jsonl
{"case":"base-synth-1","aiperf_version":"1.0.14","request_count":{"unit":"requests","avg":212},"request_error_rate":{"unit":"%","avg":0},"benchmark_duration":{"unit":"sec","avg":900.5331479040001},"time_to_first_token":{"unit":"ms","avg":82.88840691037736,"p1":53.85566357,"p5":54.13867845,"p10":54.6416925,"p25":55.510518999999995,"p50":68.711074,"p75":108.33129075,"p90":121.2864807,"p95":121.8055428,"p99":122.17817772,"min":53.000828,"max":127.052093,"std":26.838546691448823,"count":212,"sum":17572.342265},"inter_token_latency":{"unit":"ms","avg":8.146100604207437,"p1":6.460737941956946,"p5":7.002162355870841,"p10":7.177983663013698,"p25":7.585056993150685,"p50":8.104338037181995,"p75":8.665955758317025,"p90":9.219347070254404,"p95":9.62650620772994,"p99":10.01636123667319,"min":6.288018127201565,"max":10.632204706457925,"std":0.7803165536715865,"count":212,"sum":1726.9733280919766},"total_token_throughput":{"unit":"tokens/sec","avg":368.6603610420155},"output_token_throughput":{"unit":"tokens/sec","avg":120.53263400607402},"output_token_throughput_per_user":{"unit":"tokens/sec/user","avg":123.87546978715848,"p1":99.83674517484378,"p5":103.87989037145965,"p10":108.46813318041008,"p25":115.39411621945632,"p50":123.39085815183226,"p75":131.8382021394678,"p90":139.31496611313904,"p95":142.81311840263658,"p99":154.7819213131566,"min":94.05387006822838,"max":159.03262041724463,"std":11.766045475077966,"count":212,"sum":26261.599594877596},"effective_concurrency":{"unit":"requests","avg":0.9994859573119281,"p50":1,"p90":1,"p95":1,"p99":1,"min":0,"max":1,"std":0.02266668145509505},"metadata":null}
{"case":"pr-synth-1","aiperf_version":"1.0.14","request_count":{"unit":"requests","avg":216},"request_error_rate":{"unit":"%","avg":0},"benchmark_duration":{"unit":"sec","avg":901.4790056960001},"time_to_first_token":{"unit":"ms","avg":82.77037859259259,"p1":53.62545335,"p5":54.0156285,"p10":54.493882,"p25":55.56691575,"p50":68.434345,"p75":108.68767199999999,"p90":120.27288949999999,"p95":120.7150545,"p99":121.23310484999999,"min":53.215044,"max":121.67577899999999,"std":27.075771700057704,"count":216,"sum":17878.401776},"inter_token_latency":{"unit":"ms","avg":8.00095124525259,"p1":6.315448659197651,"p5":6.802027202054795,"p10":7.075012590019568,"p25":7.4791974109589034,"p50":7.975159994129158,"p75":8.500515007338551,"p90":8.9618592592955,"p95":9.224005957925636,"p99":9.717014390117416,"min":5.833077043052837,"max":10.57470850293542,"std":0.7558369308427796,"count":216,"sum":1728.2054689745596},"total_token_throughput":{"unit":"tokens/sec","avg":375.2221017581923},"output_token_throughput":{"unit":"tokens/sec","avg":122.6779796297538},"output_token_throughput_per_user":{"unit":"tokens/sec/user","avg":126.11310089727424,"p1":102.91237630265553,"p5":108.41315706073618,"p10":111.58399190897498,"p25":117.63993113841663,"p50":125.38934201247238,"p75":133.704317946908,"p90":141.34264275972635,"p95":147.01730137498913,"p99":158.3476980162296,"min":94.56525442024346,"max":171.43610355549725,"std":12.061156716388089,"count":216,"sum":27240.429793811236},"effective_concurrency":{"unit":"requests","avg":0.999477766088185,"p50":1,"p90":1,"p95":1,"p99":1,"min":0,"max":1,"std":0.0228464698270075},"metadata":null}
{"case":"pd-synth-1","aiperf_version":"1.0.14","request_count":{"unit":"requests","avg":211},"request_error_rate":{"unit":"%","avg":0},"benchmark_duration":{"unit":"sec","avg":902.1579594240001},"time_to_first_token":{"unit":"ms","avg":119.58098357819905,"p1":93.163045,"p5":93.62569099999999,"p10":94.190992,"p25":95.020755,"p50":96.54183499999999,"p75":154.0554345,"p90":156.60144699999998,"p95":157.379981,"p99":167.1912279,"min":92.758916,"max":169.043408,"std":29.61565809837878,"count":211,"sum":25231.587535},"inter_token_latency":{"unit":"ms","avg":8.128630736044,"p1":6.624585460861057,"p5":7.016400275929549,"p10":7.23427282778865,"p25":7.558477872798434,"p50":8.063904884540117,"p75":8.713239306262231,"p90":9.107422074363992,"p95":9.441840479452054,"p99":10.217624141291584,"min":6.050207086105675,"max":10.428298162426614,"std":0.7777513228008907,"count":211,"sum":1715.141085305284},"total_token_throughput":{"unit":"tokens/sec","avg":366.26061359625425},"output_token_throughput":{"unit":"tokens/sec","avg":119.74804224858376},"output_token_throughput_per_user":{"unit":"tokens/sec/user","avg":124.14065291812655,"p1":97.8704573386984,"p5":105.91402180055883,"p10":109.80055517739183,"p25":114.76792017503594,"p50":124.00939920771766,"p75":132.30206765870437,"p90":138.23089394123346,"p95":142.52874998548066,"p99":150.95413127652054,"min":95.89292369900025,"max":165.28359868813482,"std":11.800059209324106,"count":211,"sum":26193.6777657247},"effective_concurrency":{"unit":"requests","avg":0.9994738784634168,"p50":1,"p90":1,"p95":1,"p99":1,"min":0,"max":1,"std":0.022931304644783657},"metadata":null}
{"case":"base-synth-32","aiperf_version":"1.0.14","request_count":{"unit":"requests","avg":1975},"request_error_rate":{"unit":"%","avg":0},"benchmark_duration":{"unit":"sec","avg":911.921806592},"time_to_first_token":{"unit":"ms","avg":222.04294084810124,"p1":205.06163475999998,"p5":206.6963764,"p10":207.39028059999998,"p25":208.47616499999998,"p50":210.08883699999998,"p75":227.1964655,"p90":230.95566340000002,"p95":240.69277479999997,"p99":569.25383954,"min":73.70188399999999,"max":570.457886,"std":45.93727230179164,"count":1975,"sum":438534.80817499995},"inter_token_latency":{"unit":"ms","avg":28.334407889683668,"p1":22.618289005440314,"p5":24.36481074285714,"p10":25.10443808062622,"p25":26.46330226712329,"p50":28.15063287475538,"p75":30.046637609589038,"p90":31.961224329549903,"p95":33.204005274168296,"p99":35.381485441604696,"min":19.036726160469666,"max":38.227543303326804,"std":2.68987261401169,"count":1975,"sum":55960.45558212524},"total_token_throughput":{"unit":"tokens/sec","avg":3391.5613715049153},"output_token_throughput":{"unit":"tokens/sec","avg":1108.8629771459239},"output_token_throughput_per_user":{"unit":"tokens/sec/user","avg":35.608615645023676,"p1":28.263434242156585,"p5":30.116848608442105,"p10":31.287914182128887,"p25":33.28159421501683,"p50":35.5231800453328,"p75":37.78817929889902,"p90":39.83359423647039,"p95":41.04279786424123,"p99":44.212019718619686,"min":26.15914896924526,"max":52.53004069977799,"std":3.3589611378740623,"count":1975,"sum":70327.01589892176},"effective_concurrency":{"unit":"requests","avg":31.838712537914557,"p50":32,"p90":32,"p95":32,"p99":32,"min":0,"max":32,"std":1.6527236605764961},"metadata":null}
{"case":"pr-synth-32","aiperf_version":"1.0.14","request_count":{"unit":"requests","avg":1976},"request_error_rate":{"unit":"%","avg":0.05058168942842691},"benchmark_duration":{"unit":"sec","avg":910.7120437760001},"time_to_first_token":{"unit":"ms","avg":221.26434182338056,"p1":205.115695,"p5":206.5500545,"p10":207.197304,"p25":208.38334125,"p50":209.90156299999998,"p75":226.35743374999998,"p90":229.58309649999998,"p95":239.53244475,"p99":577.6344395,"min":78.95478899999999,"max":578.948952,"std":46.34061998089093,"count":1976,"sum":437218.339443},"inter_token_latency":{"unit":"ms","avg":28.28430215588431,"p1":22.5493906130137,"p5":24.170710238258316,"p10":24.899670241682976,"p25":26.3867360518591,"p50":28.07976199510763,"p75":29.982429689334637,"p90":31.98842758219178,"p95":33.21632477103718,"p99":35.50505693493151,"min":18.379513671232875,"max":38.30256007436399,"std":2.7769860299926696,"count":1976,"sum":55889.781060027395},"total_token_throughput":{"unit":"tokens/sec","avg":3397.786564332477},"output_token_throughput":{"unit":"tokens/sec","avg":1110.8982892325853},"output_token_throughput_per_user":{"unit":"tokens/sec/user","avg":35.69512604735563,"p1":28.165002385946792,"p5":30.105678739801697,"p10":31.261305781285003,"p25":33.35286734811216,"p50":35.61283751430166,"p75":37.89782873551147,"p90":40.16117449913739,"p95":41.372393305790084,"p99":44.34775427960997,"min":26.107915451565407,"max":54.40840371990764,"std":3.499687603214901,"count":1976,"sum":70533.56906957472},"effective_concurrency":{"unit":"requests","avg":31.83991451138435,"p50":32,"p90":32,"p95":32,"p99":32,"min":0,"max":32,"std":1.777014472272906},"metadata":null}
{"case":"pd-synth-32","aiperf_version":"1.0.14","request_count":{"unit":"requests","avg":2012},"request_error_rate":{"unit":"%","avg":0},"benchmark_duration":{"unit":"sec","avg":910.745537536},"time_to_first_token":{"unit":"ms","avg":459.7096309010934,"p1":390.72460456,"p5":440.95742064999996,"p10":443.62086419999997,"p25":446.39651675,"p50":449.665221,"p75":454.09971774999997,"p90":460.4620346,"p95":504.43068085,"p99":1016.55192574,"min":121.35816899999999,"max":1070.5739879999999,"std":75.10770091977074,"count":2012,"sum":924935.7773729999},"inter_token_latency":{"unit":"ms","avg":27.29000153538261,"p1":21.92121495956947,"p5":23.29463630616438,"p10":24.15454673522505,"p25":25.53933059099804,"p50":27.134087288649706,"p75":28.91874905039139,"p90":30.67487298101761,"p95":31.8861726774951,"p99":34.12009676500976,"min":16.59354916438356,"max":36.1173857592955,"std":2.611668517686908,"count":2012,"sum":54907.48308918982},"total_token_throughput":{"unit":"tokens/sec","avg":3459.562478040689},"output_token_throughput":{"unit":"tokens/sec","avg":1131.095778261068},"output_token_throughput_per_user":{"unit":"tokens/sec/user","avg":36.98216671502643,"p1":29.308296811394612,"p5":31.361564682323504,"p10":32.599972005156225,"p25":34.57964255081097,"p50":36.854012795614196,"p75":39.15529425189378,"p90":41.40007311274038,"p95":42.92833712376081,"p99":45.61791002930679,"min":27.68749672704733,"max":60.26438286912136,"std":3.5827188866693263,"count":2012,"sum":74408.11943063317},"effective_concurrency":{"unit":"requests","avg":31.823010452412515,"p50":32,"p90":32,"p95":32,"p99":32,"min":0,"max":32,"std":1.8781083687949196},"metadata":null}
{"case":"base-256k-1","aiperf_version":"1.0.14","request_count":{"unit":"requests","avg":126},"request_error_rate":{"unit":"%","avg":0},"benchmark_duration":{"unit":"sec","avg":931.9239726080001},"time_to_first_token":{"unit":"ms","avg":602.5140298650794,"p1":95.73179449999999,"p5":188.09603975,"p10":198.4239505,"p25":228.0623315,"p50":351.6051225,"p75":682.73609175,"p90":975.0432175,"p95":2088.2041675,"p99":3983.16855925,"min":91.007162,"max":4537.71677,"std":712.6324703406924,"count":126,"sum":75916.767763},"inter_token_latency":{"unit":"ms","avg":9.240696487304566,"p1":4.555043434631586,"p5":6.392993173444091,"p10":6.9233285756102205,"p25":7.682692374971176,"p50":8.95303156216346,"p75":10.7535067383989,"p90":12.266555791826088,"p95":13.060545896492105,"p99":14.730189227727273,"min":4.348647050636338,"max":16.716698236842106,"std":2.177582946987712,"count":126,"sum":1164.3277574003753},"total_token_throughput":{"unit":"tokens/sec","avg":11496.325640804229},"output_token_throughput":{"unit":"tokens/sec","avg":110.91104691546698},"output_token_throughput_per_user":{"unit":"tokens/sec/user","avg":114.50661624661264,"p1":67.907902826559,"p5":76.57061204882612,"p10":81.52282578246108,"p25":92.99957378852262,"p50":111.69402023035991,"p75":130.16271632638217,"p90":144.43919459628327,"p95":156.42606335890747,"p99":219.99725263555814,"min":59.82042541128663,"max":229.95657922012077,"std":28.43821649822635,"count":126,"sum":14427.833647073192},"effective_concurrency":{"unit":"requests","avg":0.9457832920876889,"p50":1,"p90":2,"p95":3,"p99":3,"min":0,"max":3,"std":0.7640702631324834},"metadata":{"dataset":{"source_type":"public_dataset","loader":"semianalysis_cc_traces_weka_062126_256k","hf_dataset_name":"semianalysisai/cc-traces-weka-062126-256k","hf_split":"train","num_dataset_entries":393},"metric_duration_coverage":[{"phase_name":"profiling","expected_duration_seconds":900,"required_ratio":0.95,"ttft_ratio":0.9987946331022223,"inter_token_latency_ratio":1}],"scenario":"agentx","submission_valid":true}}
{"case":"pr-256k-1","aiperf_version":"1.0.14","request_count":{"unit":"requests","avg":126},"request_error_rate":{"unit":"%","avg":0},"benchmark_duration":{"unit":"sec","avg":930.3988277760001},"time_to_first_token":{"unit":"ms","avg":602.1868529444444,"p1":96.9590305,"p5":191.92086725,"p10":200.8870705,"p25":229.57082474999999,"p50":349.3480305,"p75":687.23060875,"p90":976.7743849999999,"p95":2082.0906345,"p99":3984.850161,"min":91.63113299999999,"max":4537.196360999999,"std":711.8682096783959,"count":126,"sum":75875.543471},"inter_token_latency":{"unit":"ms","avg":8.965195842213635,"p1":5.052709207237473,"p5":6.366109697395017,"p10":6.8810223771762375,"p25":7.61790107365679,"p50":8.60469638154863,"p75":10.248566226911894,"p90":11.548376272964463,"p95":12.756036862445255,"p99":13.704816737013221,"min":4.291575382399804,"max":14.986721454545455,"std":1.9623639135427196,"count":126,"sum":1129.6146761189182},"total_token_throughput":{"unit":"tokens/sec","avg":11515.135572323288},"output_token_throughput":{"unit":"tokens/sec","avg":111.09291015705533},"output_token_throughput_per_user":{"unit":"tokens/sec/user","avg":117.03642059769263,"p1":72.97805566401382,"p5":78.39483380288168,"p10":86.5927470039093,"p25":97.57469820716369,"p50":116.21564405145418,"p75":131.26982825129298,"p90":145.33933381342774,"p95":157.0852561520545,"p99":197.91362819761684,"min":66.72573471342534,"max":233.01466498785126,"std":26.498977700456127,"count":126,"sum":14746.58899530927},"effective_concurrency":{"unit":"requests","avg":0.9035367077678901,"p50":1,"p90":2,"p95":3,"p99":3,"min":0,"max":3,"std":0.7310978926976947},"metadata":{"dataset":{"source_type":"public_dataset","loader":"semianalysis_cc_traces_weka_062126_256k","hf_dataset_name":"semianalysisai/cc-traces-weka-062126-256k","hf_split":"train","num_dataset_entries":393},"metric_duration_coverage":[{"phase_name":"profiling","expected_duration_seconds":900,"required_ratio":0.95,"ttft_ratio":1,"inter_token_latency_ratio":1}],"scenario":"agentx","submission_valid":true}}
{"case":"pd-256k-1","aiperf_version":"1.0.14","request_count":{"unit":"requests","avg":117},"request_error_rate":{"unit":"%","avg":0},"benchmark_duration":{"unit":"sec","avg":902.3322385920001},"time_to_first_token":{"unit":"ms","avg":890.8620222393162,"p1":150.13234236,"p5":316.55037799999997,"p10":398.98650819999995,"p25":458.995413,"p50":658.273345,"p75":1170.362435,"p90":1582.9387974,"p95":1813.4571679999997,"p99":4263.98010088,"min":134.982373,"max":5033.541059,"std":758.1474113895362,"count":117,"sum":104230.856602},"inter_token_latency":{"unit":"ms","avg":8.716733430113134,"p1":5.9331200649225995,"p5":6.192714173764535,"p10":6.758684120232474,"p25":7.540729830388692,"p50":8.616723361904763,"p75":9.58890953488372,"p90":11.030681898361973,"p95":11.804791578015832,"p99":12.791906477040861,"min":5.912212541038526,"max":13.289499895652172,"std":1.6355329157502194,"count":117,"sum":1019.8578113232368},"total_token_throughput":{"unit":"tokens/sec","avg":11276.23141292716},"output_token_throughput":{"unit":"tokens/sec","avg":97.04666941968837},"output_token_throughput_per_user":{"unit":"tokens/sec/user","avg":118.73457268013709,"p1":78.17466266068641,"p5":84.72074244867966,"p10":90.65634979059486,"p25":104.28714509841565,"p50":116.05339500872009,"p75":132.6131584730777,"p90":147.9792082719136,"p95":161.48031030559858,"p99":168.54593462717867,"min":75.24737633860568,"max":169.1414158504427,"std":21.970657993747057,"count":117,"sum":13891.94500357604},"effective_concurrency":{"unit":"requests","avg":0.86435236086377,"p50":1,"p90":1,"p95":2,"p99":3,"min":0,"max":4,"std":0.6480662750226318},"metadata":{"dataset":{"source_type":"public_dataset","loader":"semianalysis_cc_traces_weka_062126_256k","hf_dataset_name":"semianalysisai/cc-traces-weka-062126-256k","hf_split":"train","num_dataset_entries":393},"metric_duration_coverage":[{"phase_name":"profiling","expected_duration_seconds":900,"required_ratio":0.95,"ttft_ratio":1,"inter_token_latency_ratio":1}],"scenario":"agentx","submission_valid":true}}
{"case":"base-256k-32","aiperf_version":"1.0.14","request_count":{"unit":"requests","avg":698},"request_error_rate":{"unit":"%","avg":0},"benchmark_duration":{"unit":"sec","avg":1012.30688896},"time_to_first_token":{"unit":"ms","avg":922.3826017507163,"p1":211.77745368,"p5":296.31656619999995,"p10":335.2583296,"p25":408.37062549999996,"p50":561.5057865,"p75":952.0359962499999,"p90":2001.3185950000013,"p95":2992.7574136499993,"p99":4727.903394579999,"min":94.42409699999999,"max":6444.0394909999995,"std":945.0572173919973,"count":698,"sum":643823.0560219999},"inter_token_latency":{"unit":"ms","avg":41.068256838147114,"p1":7.431942104240827,"p5":10.011671120263305,"p10":13.62446451976692,"p25":34.035852554345446,"p50":41.86065130864197,"p75":50.372571561773526,"p90":58.934234710405875,"p95":66.29572411994047,"p99":84.042266648053,"min":6.732727328125,"max":234.06104284999998,"std":18.86117331612255,"count":698,"sum":28665.643273026686},"total_token_throughput":{"unit":"tokens/sec","avg":60394.467518903904},"output_token_throughput":{"unit":"tokens/sec","avg":513.2307407190058},"output_token_throughput_per_user":{"unit":"tokens/sec/user","avg":33.369091978708866,"p1":11.898776897076417,"p5":15.083929362575729,"p10":16.96806968942494,"p25":19.85210601342834,"p50":23.888782843088034,"p75":29.380823692935465,"p90":73.40015991508396,"p95":99.88453466628957,"p99":134.55479293935184,"min":4.272389748518973,"max":148.52821913975987,"std":26.16118408133011,"count":698,"sum":23291.626201138788},"effective_concurrency":{"unit":"requests","avg":18.5368489858929,"p50":26,"p90":31,"p95":33,"p99":34,"min":0,"max":36,"std":12.624920271461848},"metadata":{"dataset":{"source_type":"public_dataset","loader":"semianalysis_cc_traces_weka_062126_256k","hf_dataset_name":"semianalysisai/cc-traces-weka-062126-256k","hf_split":"train","num_dataset_entries":393},"metric_duration_coverage":[{"phase_name":"profiling","expected_duration_seconds":900,"required_ratio":0.95,"ttft_ratio":0.9999853448533333,"inter_token_latency_ratio":1}],"scenario":"agentx","submission_valid":true}}
{"case":"pr-256k-32","aiperf_version":"1.0.14","request_count":{"unit":"requests","avg":698},"request_error_rate":{"unit":"%","avg":0},"benchmark_duration":{"unit":"sec","avg":1039.85827072},"time_to_first_token":{"unit":"ms","avg":937.4606245114613,"p1":195.77198534,"p5":290.1647066,"p10":334.6073467,"p25":415.34112999999996,"p50":562.73971,"p75":1026.7155082499999,"p90":2082.894455300003,"p95":3067.17514715,"p99":4640.565798009989,"min":94.759022,"max":6357.760517,"std":953.0061324326468,"count":698,"sum":654347.515909},"inter_token_latency":{"unit":"ms","avg":40.14177060467138,"p1":7.792092798755951,"p5":10.066146180208333,"p10":12.423566414300899,"p25":33.42737881980924,"p50":41.1314208801282,"p75":48.89617799033493,"p90":58.41783444832669,"p95":64.1786827299388,"p99":85.46812801823035,"min":5.727904683818333,"max":221.36768215,"std":18.70840107022411,"count":698,"sum":28018.95588206062},"total_token_throughput":{"unit":"tokens/sec","avg":58841.843813969965},"output_token_throughput":{"unit":"tokens/sec","avg":531.2316865437896},"output_token_throughput_per_user":{"unit":"tokens/sec/user","avg":34.430017972033234,"p1":11.70037955235355,"p5":15.581775276328818,"p10":17.118060098207675,"p25":20.451503461023933,"p50":24.312337572358736,"p75":29.915598991036344,"p90":80.49499201521984,"p95":99.34301835931215,"p99":128.3429763065449,"min":4.51737123634151,"max":174.58391073180016,"std":26.989825555976992,"count":698,"sum":24032.152544479195},"effective_concurrency":{"unit":"requests","avg":18.22859750572363,"p50":26,"p90":30,"p95":31,"p99":33,"min":0,"max":34,"std":12.082531356074362},"metadata":{"dataset":{"source_type":"public_dataset","loader":"semianalysis_cc_traces_weka_062126_256k","hf_dataset_name":"semianalysisai/cc-traces-weka-062126-256k","hf_split":"train","num_dataset_entries":393},"metric_duration_coverage":[{"phase_name":"profiling","expected_duration_seconds":900,"required_ratio":0.95,"ttft_ratio":0.9958585196088889,"inter_token_latency_ratio":1}],"scenario":"agentx","submission_valid":true}}
{"case":"pd-256k-32","aiperf_version":"1.0.14","request_count":{"unit":"requests","avg":773},"request_error_rate":{"unit":"%","avg":0},"benchmark_duration":{"unit":"sec","avg":1075.720203008},"time_to_first_token":{"unit":"ms","avg":1580.9838077335057,"p1":392.58537096,"p5":584.8722918,"p10":734.1276154,"p25":897.132891,"p50":1192.45,"p75":1790.485839,"p90":3029.6306944,"p95":3955.8007084,"p99":6660.60251172,"min":134.370309,"max":8765.050023,"std":1163.5100436111875,"count":773,"sum":1222100.4833779999},"inter_token_latency":{"unit":"ms","avg":29.780673730829413,"p1":7.492531514649682,"p5":9.397965002097745,"p10":11.303895470535078,"p25":27.850188742753623,"p50":32.552097004329,"p75":35.78696669696969,"p90":38.52476918451505,"p95":40.82042946496881,"p99":43.31746545573717,"min":5.626894107085501,"max":47.2886385,"std":9.415342946806275,"count":773,"sum":23020.460793931135},"total_token_throughput":{"unit":"tokens/sec","avg":63056.79685134049},"output_token_throughput":{"unit":"tokens/sec","avg":582.6917611514964},"output_token_throughput_per_user":{"unit":"tokens/sec/user","avg":41.35500425269569,"p1":23.085588809805973,"p5":24.49753752469569,"p10":25.95732682410302,"p25":27.943133836058703,"p50":30.719987098435258,"p75":35.90639938697691,"p90":88.46529654657175,"p95":106.40708411256001,"p99":133.46993653562734,"min":21.14672851069713,"max":177.71793479119842,"std":26.52957098257461,"count":773,"sum":31967.41828733377},"effective_concurrency":{"unit":"requests","avg":16.848507633224056,"p50":24,"p90":28,"p95":29,"p99":30,"min":0,"max":32,"std":11.249397944541652},"metadata":{"dataset":{"source_type":"public_dataset","loader":"semianalysis_cc_traces_weka_062126_256k","hf_dataset_name":"semianalysisai/cc-traces-weka-062126-256k","hf_split":"train","num_dataset_entries":393},"metric_duration_coverage":[{"phase_name":"profiling","expected_duration_seconds":900,"required_ratio":0.95,"ttft_ratio":1,"inter_token_latency_ratio":1}],"scenario":"agentx","submission_valid":true}}
```

### Decoder metric deltas including warmup and drain

```jsonl
{"name": "csa-main-pd-synth-1", "phase": "Succeeded", "ended": "2026-12-19T17:51:45.409450", "metrics": {"vllm:spec_decode_num_accepted_tokens_total": 66043.0, "vllm:nixl_xfer_time_seconds_sum": 2.9146930000000033, "vllm:nixl_bytes_transferred_count": 1808.0, "vllm:nixl_bytes_transferred_sum": 9274607616.0, "vllm:nixl_num_failed_transfers_total": 0.0, "vllm:prompt_tokens_by_source_total": 108954.0}}
{"name": "csa-main-pd-synth-32", "phase": "Succeeded", "ended": "2026-12-19T18:08:19.041611", "metrics": {"vllm:spec_decode_num_accepted_tokens_total": 638465.0, "vllm:nixl_xfer_time_seconds_sum": 173.74107000000012, "vllm:nixl_bytes_transferred_count": 17336.0, "vllm:nixl_bytes_transferred_sum": 74578639872.0, "vllm:nixl_num_failed_transfers_total": 0.0, "vllm:prompt_tokens_by_source_total": 62843.0}}
{"name": "csa-main-pd-256k-1", "phase": "Succeeded", "ended": "2026-12-19T18:23:49.413133", "metrics": {"vllm:spec_decode_num_accepted_tokens_total": 55025.0, "vllm:nixl_xfer_time_seconds_sum": 2.534048000000354, "vllm:nixl_bytes_transferred_count": 960.0, "vllm:nixl_bytes_transferred_sum": 15282998784.0, "vllm:nixl_num_failed_transfers_total": 0.0, "vllm:prompt_tokens_by_source_total": 769941.0}}
{"name": "csa-main-pd-256k-32", "phase": "Succeeded", "ended": "2026-12-19T18:46:52.485465", "metrics": {"vllm:spec_decode_num_accepted_tokens_total": 401665.0, "vllm:nixl_xfer_time_seconds_sum": 107.17446000000047, "vllm:nixl_bytes_transferred_count": 6944.0, "vllm:nixl_bytes_transferred_sum": 143400940032.0, "vllm:nixl_num_failed_transfers_total": 0.0, "vllm:prompt_tokens_by_source_total": 7818385.0}}
```

## Candidate GPU rerun — 3ba9485e675ebc2f5b04d77bf68333f726df7d07

Same two machines and Harbor image digest as above. This was a correctness rerun, not a rerun of the performance matrix. Applied the complete vllm/ Python delta from the original image to the candidate inside disposable containers. Both schedulers had SHA-256 `af886896b7f5a5419ae8f630e6a3299130e0c1d91be4c67cca6fc0b9993f3947`.

```bash
# In the candidate checkout, make the overlay for this specific image:
git archive --format=tar.gz HEAD $(git diff --name-only --diff-filter=AM 9192bb291ca9f67c264152a46458a9dbf97daf48 HEAD -- vllm) > runtime.tar.gz
# Inside a disposable copy of the image, before the server command above:
cd /usr/local/lib/python3.14/dist-packages
tar xzf /candidate/runtime.tar.gz
rm -f vllm/v1/attention/ops/turboquant_soa/triton_turboquant_decode_v2.py
```

Run the same checksum probe and arguments as above with these two changes: request `max_tokens=2` in the P call and assert `pre["usage"]["completion_tokens"] == 1` before the D call. The normal model backoff may also cap generation, so the no-backoff case is isolated by the CPU tests. Native checksums were present on all seven requests. The D metrics reported 56 transfers, 20,922,235,392 bytes, 1,416,965 externally supplied tokens, zero failed transfers and zero failed notifications. Retrieval succeeded in all cases. Five of seven matched the local reference over eight generated IDs; the 46- and 8,196-token cases differed in separators.

```text
configmap/csa-pr-3ba9 created
pod/csa-pr-3ba9-producer created
pod/csa-pr-3ba9-consumer created
READY ['csa-pr-3ba9-consumer', 'csa-pr-3ba9-producer']
http://P_HOST:18080 0.215 {'prompt_tokens': 46, 'total_tokens': 47, 'completion_tokens': 1, 'completion_tokens_details': None} ':'
checksums 368
{'remote_host': 'P_IB', 'remote_port': 15600, 'remote_num_tokens': 45} [2, 2, 2, 2, 2, 2, 2, 2, 1, 1]
http://D_HOST:18080 0.459 {'prompt_tokens': 46, 'total_tokens': 54, 'completion_tokens': 8, 'completion_tokens_details': None} ' 700001. 1, '
metrics delta {'vllm:nixl_xfer_time_seconds_count': 8.0, 'vllm:nixl_xfer_time_seconds_sum': 0.02585, 'vllm:nixl_post_time_seconds_count': 8.0, 'vllm:nixl_post_time_seconds_sum': 0.00143, 'vllm:nixl_bytes_transferred_count': 8.0, 'vllm:nixl_bytes_transferred_sum': 14799360.0, 'vllm:nixl_num_descriptors_count': 8.0, 'vllm:nixl_num_descriptors_sum': 144.0, 'vllm:prompt_tokens_by_source_total': 45.0}
http://D_HOST:18080 0.081 {'prompt_tokens': 46, 'total_tokens': 54, 'completion_tokens': 8, 'completion_tokens_details': None} ' 700001\n1\n2\n'
first diff 3 {'.': -1.2490661144256592, '\n': -1.2490661144256592, ',': -1.8740661144256592, '.\n': -2.249066114425659, ';': -2.249066114425659} {'\n': -1.0551525354385376, '.': -1.4301525354385376, ',': -1.9301525354385376, '.\n': -2.180152416229248, ';': -2.305152416229248}
DELTA 0.1184532642364502
code True True
MATCH False False
http://P_HOST:18080 0.146 {'prompt_tokens': 586, 'total_tokens': 587, 'completion_tokens': 1, 'completion_tokens_details': None} ':'
checksums 628
{'remote_host': 'P_IB', 'remote_port': 15600, 'remote_num_tokens': 585} [5, 5, 5, 5, 5, 5, 5, 5, 10, 1]
http://D_HOST:18080 0.094 {'prompt_tokens': 586, 'total_tokens': 594, 'completion_tokens': 8, 'completion_tokens_details': None} ' 700055\n1\n2\n'
metrics delta {'vllm:nixl_xfer_time_seconds_count': 8.0, 'vllm:nixl_xfer_time_seconds_sum': 0.01799899999999999, 'vllm:nixl_post_time_seconds_count': 8.0, 'vllm:nixl_post_time_seconds_sum': 0.0002000000000000001, 'vllm:nixl_bytes_transferred_count': 8.0, 'vllm:nixl_bytes_transferred_sum': 42834432.0, 'vllm:nixl_num_descriptors_count': 8.0, 'vllm:nixl_num_descriptors_sum': 336.0, 'vllm:prompt_tokens_by_source_total': 585.0}
http://D_HOST:18080 0.178 {'prompt_tokens': 586, 'total_tokens': 594, 'completion_tokens': 8, 'completion_tokens_details': None} ' 700055\n1\n2\n'
DELTA 0.010800302028656006
code True True
MATCH True True
http://P_HOST:18080 0.521 {'prompt_tokens': 8196, 'total_tokens': 8197, 'completion_tokens': 1, 'completion_tokens_details': None} ':'
checksums 640
{'remote_host': 'P_IB', 'remote_port': 15600, 'remote_num_tokens': 8195} [5, 5, 5, 5, 5, 5, 5, 5, 129, 1]
http://D_HOST:18080 0.102 {'prompt_tokens': 8196, 'total_tokens': 8204, 'completion_tokens': 8, 'completion_tokens_details': None} ' 700816, 1, '
metrics delta {'vllm:nixl_xfer_time_seconds_count': 8.0, 'vllm:nixl_xfer_time_seconds_sum': 0.029322999999999995, 'vllm:nixl_post_time_seconds_count': 8.0, 'vllm:nixl_post_time_seconds_sum': 0.0002419999999999998, 'vllm:nixl_bytes_transferred_count': 8.0, 'vllm:nixl_bytes_transferred_sum': 154149888.0, 'vllm:nixl_num_descriptors_count': 8.0, 'vllm:nixl_num_descriptors_sum': 408.0, 'vllm:prompt_tokens_by_source_total': 8195.0}
http://D_HOST:18080 0.567 {'prompt_tokens': 8196, 'total_tokens': 8204, 'completion_tokens': 8, 'completion_tokens_details': None} ' 700816\n1\n2\n'
first diff 3 {',': -1.4104464054107666, '.': -1.4104464054107666, '\n': -1.6604464054107666, ';': -1.9104464054107666, '.\n': -2.2854464054107666} {'\n': -1.3785688877105713, '.': -1.5035688877105713, ';': -1.7535688877105713, ',': -1.7535688877105713, '.\n': -2.1285688877105713}
DELTA 0.14441311359405518
code True True
MATCH False False
http://P_HOST:18080 1.954 {'prompt_tokens': 32036, 'total_tokens': 32037, 'completion_tokens': 1, 'completion_tokens_details': None} ':'
checksums 648
{'remote_host': 'P_IB', 'remote_port': 15600, 'remote_num_tokens': 32035} [5, 5, 5, 5, 5, 5, 5, 5, 501, 1]
http://D_HOST:18080 0.185 {'prompt_tokens': 32036, 'total_tokens': 32044, 'completion_tokens': 8, 'completion_tokens_details': None} ' 703200. 1, '
metrics delta {'vllm:nixl_xfer_time_seconds_count': 8.0, 'vllm:nixl_xfer_time_seconds_sum': 0.08268699999999998, 'vllm:nixl_post_time_seconds_count': 8.0, 'vllm:nixl_post_time_seconds_sum': 0.0004089999999999992, 'vllm:nixl_bytes_transferred_count': 8.0, 'vllm:nixl_bytes_transferred_sum': 502127616.0, 'vllm:nixl_num_descriptors_count': 8.0, 'vllm:nixl_num_descriptors_sum': 384.0, 'vllm:prompt_tokens_by_source_total': 32035.0}
http://D_HOST:18080 1.969 {'prompt_tokens': 32036, 'total_tokens': 32044, 'completion_tokens': 8, 'completion_tokens_details': None} ' 703200. 1, '
DELTA 0.005784720182418823
code True True
MATCH True True
http://P_HOST:18080 4.002 {'prompt_tokens': 65536, 'total_tokens': 65537, 'completion_tokens': 1, 'completion_tokens_details': None} ':'
checksums 648
{'remote_host': 'P_IB', 'remote_port': 15600, 'remote_num_tokens': 65535} [5, 5, 5, 5, 5, 5, 5, 5, 1024, 1]
http://D_HOST:18080 0.291 {'prompt_tokens': 65536, 'total_tokens': 65544, 'completion_tokens': 8, 'completion_tokens_details': None} ' 706550. 1, '
metrics delta {'vllm:nixl_xfer_time_seconds_count': 8.0, 'vllm:nixl_xfer_time_seconds_sum': 0.16124599999999994, 'vllm:nixl_post_time_seconds_count': 8.0, 'vllm:nixl_post_time_seconds_sum': 0.000281, 'vllm:nixl_bytes_transferred_count': 8.0, 'vllm:nixl_bytes_transferred_sum': 984815616.0, 'vllm:nixl_num_descriptors_count': 8.0, 'vllm:nixl_num_descriptors_sum': 456.0, 'vllm:prompt_tokens_by_source_total': 65535.0}
http://D_HOST:18080 3.97 {'prompt_tokens': 65536, 'total_tokens': 65544, 'completion_tokens': 8, 'completion_tokens_details': None} ' 706550. 1, '
DELTA 0.03101259469985962
code True True
MATCH True True
http://P_HOST:18080 17.306 {'prompt_tokens': 262036, 'total_tokens': 262037, 'completion_tokens': 1, 'completion_tokens_details': None} ':'
checksums 652
{'remote_host': 'P_IB', 'remote_port': 15600, 'remote_num_tokens': 262035} [5, 5, 5, 5, 5, 5, 5, 5, 4095, 1]
http://D_HOST:18080 0.903 {'prompt_tokens': 262036, 'total_tokens': 262044, 'completion_tokens': 8, 'completion_tokens_details': None} ' 726200. 1, '
metrics delta {'vllm:nixl_xfer_time_seconds_count': 8.0, 'vllm:nixl_xfer_time_seconds_sum': 0.624913, 'vllm:nixl_post_time_seconds_count': 8.0, 'vllm:nixl_post_time_seconds_sum': 0.0005249999999999994, 'vllm:nixl_bytes_transferred_count': 8.0, 'vllm:nixl_bytes_transferred_sum': 3864041472.0, 'vllm:nixl_num_descriptors_count': 8.0, 'vllm:nixl_num_descriptors_sum': 792.0, 'vllm:prompt_tokens_by_source_total': 262035.0}
http://D_HOST:18080 16.964 {'prompt_tokens': 262036, 'total_tokens': 262044, 'completion_tokens': 8, 'completion_tokens_details': None} ' 726200. 1, '
DELTA 0.10337918996810913
code True True
MATCH True True
http://P_HOST:18080 94.264 {'prompt_tokens': 1048536, 'total_tokens': 1048537, 'completion_tokens': 1, 'completion_tokens_details': None} ':'
checksums 652
{'remote_host': 'P_IB', 'remote_port': 15600, 'remote_num_tokens': 1048535} [5, 5, 5, 5, 5, 5, 5, 5, 16384, 1]
http://D_HOST:18080 3.645 {'prompt_tokens': 1048536, 'total_tokens': 1048544, 'completion_tokens': 8, 'completion_tokens_details': None} ' 804850. 1, '
metrics delta {'vllm:nixl_xfer_time_seconds_count': 8.0, 'vllm:nixl_xfer_time_seconds_sum': 2.4800570000000004, 'vllm:nixl_post_time_seconds_count': 8.0, 'vllm:nixl_post_time_seconds_sum': 0.00046999999999999993, 'vllm:nixl_bytes_transferred_count': 8.0, 'vllm:nixl_bytes_transferred_sum': 15359467008.0, 'vllm:nixl_num_descriptors_count': 8.0, 'vllm:nixl_num_descriptors_sum': 632.0, 'vllm:prompt_tokens_by_source_total': 1048535.0}
http://D_HOST:18080 92.189 {'prompt_tokens': 1048536, 'total_tokens': 1048544, 'completion_tokens': 8, 'completion_tokens_details': None} ' 804850. 1, '
DELTA 0.07018429040908813
code True True
MATCH True True
```