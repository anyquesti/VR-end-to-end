using UnityEngine;
using System.Collections.Generic;
public class GaussianSplattingSequencePlayer : MonoBehaviour
{
    [Header("Timeline Settings")]
    public float fps = 30f;
    public bool loop = true;
    [Header("Preload Settings")]
    public int preloadCount = 5;
    public int maxResidentFrames = 10;
    private Transform[] frameObjects;
    private float timer = 0f;
    private int currentIdx = -1;
    void Start()
    {
        int totalFrames = transform.childCount;
        frameObjects = new Transform[totalFrames];
        for (int i = 0; i < totalFrames; i++)
        {
            frameObjects[i] = transform.GetChild(i);
            frameObjects[i].gameObject.SetActive(false);
        }
        for (int i = 0; i < Mathf.Min(preloadCount, totalFrames); i++)
        {
            frameObjects[i].gameObject.SetActive(true);
        }
        Application.targetFrameRate = 30;
    }
    void Update()
    {
        timer += Time.deltaTime;
        int idx = Mathf.FloorToInt(timer * fps) % frameObjects.Length;
        if (idx != currentIdx)
        {
            if (currentIdx >= 0 && currentIdx < frameObjects.Length)
                frameObjects[currentIdx].gameObject.SetActive(false);
            if (idx >= 0 && idx < frameObjects.Length)
                frameObjects[idx].gameObject.SetActive(true);
            currentIdx = idx;
            ManageMemory(idx);
        }
    }
    void ManageMemory(int activeIdx)
    {
        for (int i = 0; i < frameObjects.Length; i++)
        {
            int dist = Mathf.Abs(i - activeIdx);
            bool shouldBeActive = dist <= maxResidentFrames / 2;
            if (frameObjects[i].gameObject.activeSelf != shouldBeActive)
                frameObjects[i].gameObject.SetActive(shouldBeActive);
        }
    }
}
