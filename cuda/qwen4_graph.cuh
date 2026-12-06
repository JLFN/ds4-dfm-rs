/* cuda/qwen4_graph.cuh -- decode-step CUDA graph primitives for Qwen4.
 * Port of cuda/ds41_graph.cuh, kept separate so ds41's files stay untouched.
 * Include after ds4_ds41_gpu.cuh (it supplies v41_pdl_*). */
#pragma once
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <cuda_runtime.h>

static void v41_pdl_register_small(void);
static int  v41_pdl_is_ready(const void *func);

/* Blocking stream: graphs replay on it, and the legacy default stream's
 * implicit ordering against it is what keeps eager stream-0 work ordered. */
static cudaStream_t g_qwen4_graph_stream = (cudaStream_t)0;

extern "C" int ds4_gpu_qwen4_graph_capture_begin(void) {
    v41_pdl_register_small();
    if (!g_qwen4_graph_stream && cudaStreamCreate(&g_qwen4_graph_stream) != cudaSuccess) {
        (void)cudaGetLastError();
        fprintf(stderr, "ds4: [qwen4 graph] capture stream create failed\n");
        return 0;
    }
    if (ds4_capture_active()) return 0;   /* never nest inside another capture */
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(g_qwen4_graph_stream, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) {
        (void)cudaGetLastError();
        return 0;
    }
    /* ThreadLocal: an unsafe call voids the capture, so the caller falls back
     * to direct dispatch instead of replaying a graph that lost a step. */
    if (cudaStreamBeginCapture(g_qwen4_graph_stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        fprintf(stderr, "ds4: [qwen4 graph] capture begin failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 0;
    }
    ds4_capture_set_stream(g_qwen4_graph_stream);
    return 1;
}

static uint64_t g_qwen4_pdl_skipped = 0;
static int g_qwen4_pdl_arch_ok = -1;   /* -1 untested / 0 skip / 1 rewrite */
static int qwen4_graph_pdl_edges(cudaGraph_t graph) {
    if (g_v41_pdl_n == 0) return 0;
    if (g_qwen4_pdl_arch_ok < 0) {
        int major = 0;
        g_qwen4_pdl_arch_ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0) == cudaSuccess && major >= 9 ? 1 : 0;
        if (!g_qwen4_pdl_arch_ok) {
            (void)cudaGetLastError();
            fprintf(stderr, "ds4: [qwen4 graph] PDL edge rewrite skipped (device below compute capability 9)\n");
        }
    }
    if (!g_qwen4_pdl_arch_ok) return 0;
    size_t ne = 0;
    if (cudaGraphGetEdges(graph, NULL, NULL, NULL, &ne) != cudaSuccess) { (void)cudaGetLastError(); return -1; }
    if (ne == 0) return 0;
    cudaGraphNode_t *from = (cudaGraphNode_t *)malloc(ne * sizeof *from), *to = (cudaGraphNode_t *)malloc(ne * sizeof *to);
    cudaGraphEdgeData *ed = (cudaGraphEdgeData *)malloc(ne * sizeof *ed);
    int n = 0, bad = 0, skipped = 0;
    if (!from || !to || !ed || cudaGraphGetEdges(graph, from, to, ed, &ne) != cudaSuccess) bad = 1;
    for (size_t i = 0; !bad && i < ne; i++) {
        if (ed[i].type != cudaGraphDependencyTypeDefault || ed[i].from_port != cudaGraphKernelNodePortDefault) continue;
        cudaGraphNodeType tf, tt;
        if (cudaGraphNodeGetType(from[i], &tf) != cudaSuccess || cudaGraphNodeGetType(to[i], &tt) != cudaSuccess) { bad = 1; break; }
        if (tf != cudaGraphNodeTypeKernel || tt != cudaGraphNodeTypeKernel) continue;
        cudaKernelNodeParams kp; memset(&kp, 0, sizeof kp);
        /* Unreadable params mean a library kernel (cuBLAS): keep its edge. */
        if (cudaGraphKernelNodeGetParams(to[i], &kp) != cudaSuccess) { (void)cudaGetLastError(); continue; }
        if (!v41_pdl_is_ready(kp.func)) continue;
        cudaGraphEdgeData pe; memset(&pe, 0, sizeof pe);
        pe.from_port = cudaGraphKernelNodePortLaunchCompletion; pe.type = cudaGraphDependencyTypeProgrammatic;
        cudaError_t er = cudaGraphRemoveDependencies(graph, &from[i], &to[i], &ed[i], 1);
        if (er == cudaErrorNotSupported) { (void)cudaGetLastError(); skipped++; continue; }
        if (er != cudaSuccess) { bad = 1; break; }
        const cudaError_t ea = cudaGraphAddDependencies(graph, &from[i], &to[i], &pe, 1);
        if (ea == cudaErrorNotSupported) {
            (void)cudaGetLastError();
            if (cudaGraphAddDependencies(graph, &from[i], &to[i], &ed[i], 1) != cudaSuccess) { bad = 1; break; }
            skipped++; continue;
        }
        if (ea != cudaSuccess) { bad = 1; break; }
        n++;
    }
    free(from); free(to); free(ed);
    /* Fail closed: a graph missing a required edge is worse than a direct step. */
    if (bad) { fprintf(stderr, "ds4: [qwen4 graph] PDL edge rewrite failed: %s\n", cudaGetErrorString(cudaGetLastError())); return -1; }
    if (skipped) g_qwen4_pdl_skipped += skipped;
    return n;
}

extern "C" void *ds4_gpu_qwen4_graph_capture_end(void) {
    ds4_capture_set_stream((cudaStream_t)0);   /* restore on every exit */
    cudaGraph_t graph = NULL;
    const cudaError_t e = cudaStreamEndCapture(g_qwen4_graph_stream, &graph);
    if (e != cudaSuccess || !graph) {
        fprintf(stderr, "ds4: [qwen4 graph] capture voided: %s\n", cudaGetErrorString(e));
        (void)cudaGetLastError();
        if (graph) (void)cudaGraphDestroy(graph);
        return NULL;
    }
    size_t n_nodes = 0;
    (void)cudaGraphGetNodes(graph, NULL, &n_nodes);
    const int n_pdl = qwen4_graph_pdl_edges(graph);
    if (n_pdl < 0) { (void)cudaGraphDestroy(graph); return NULL; }
    cudaGraphExec_t exec = NULL;
    const cudaError_t ei = cudaGraphInstantiate(&exec, graph, 0);
    (void)cudaGraphDestroy(graph);
    if (ei != cudaSuccess || !exec) {
        fprintf(stderr, "ds4: [qwen4 graph] instantiate failed (%zu nodes): %s\n", n_nodes, cudaGetErrorString(ei));
        (void)cudaGetLastError();
        return NULL;
    }
    fprintf(stderr, "ds4: [qwen4 graph] decode step captured: %zu nodes (%d edges made programmatic, %llu unsupported kept ordinary)\n",
            n_nodes, n_pdl, (unsigned long long)g_qwen4_pdl_skipped);
    return (void *)exec;
}

extern "C" int ds4_gpu_qwen4_graph_launch(void *exec) {
    if (!exec) return 0;
    return cuda_ok(cudaGraphLaunch((cudaGraphExec_t)exec, g_qwen4_graph_stream), "qwen4 decode graph launch");
}

extern "C" void ds4_gpu_qwen4_graph_free(void *exec) {
    if (exec) (void)cudaGraphExecDestroy((cudaGraphExec_t)exec);
}
